"""Analysis core for the AEP teaching demo (MNE-Python).

Mirrors EEG_Tag2_AEP.m: DSI-24 recording referenced to Pz, tones as markers,
AEP at Cz against linked ears. All amplitudes returned to the browser are in uV.
"""
import base64
import io
import os
import re
import threading
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
from scipy import stats as sstats  # noqa: E402

mne.set_log_level("ERROR")

NON_EEG = ["CM", "TMP", "ECG", "RSP", "TRIGGER", "X1", "X2", "X3"]
HW_REF = "Pz"
DISPLAY_ORDER = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
                 "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2", "A1", "A2"]
ICA_HIDE = {"brain", "other"}


def _clean_name(n):
    n = re.sub(r"^EEG\s*", "", n.strip())
    n = re.sub(r"-.*$", "", n)
    return n


OLD_NAMES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


def _montage():
    """Idealised spherical 10-05 positions (MNE 'spherical_1005', from eeg_positions),
    i.e. the electrodes exactly where the 10-20 system defines them on a sphere, as in
    EEGLAB. Adds the old 10-20 names T3/T4/T5/T6 and earlobe positions for A1/A2.
    Returns (montage, sphere) with the sphere fitted through Fpz, Oz, T7, T8 (EEGLAB style)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sph = mne.channels.make_standard_montage("spherical_1005")
    p = sph.get_positions()
    ch = {k: np.asarray(v, float) for k, v in p["ch_pos"].items()}
    r = float(np.linalg.norm(ch["Cz"]))
    for new_name, old in OLD_NAMES.items():
        if new_name in ch and old not in ch:
            ch[old] = ch[new_name].copy()
    # earlobes: 20 deg below the horizon, slightly posterior
    el, az = np.deg2rad(-20), np.deg2rad(10)
    for name, sx in (("A1", -1), ("A2", 1)):
        if name not in ch:
            ch[name] = r * np.array([sx * np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), np.sin(el)])
    mont = mne.channels.make_dig_montage(ch_pos=ch, nasion=p["nasion"], lpa=p["lpa"],
                                         rpa=p["rpa"], coord_frame="head")
    hz = [ch[n] for n in ("Fpz", "Oz", "T7", "T8")]
    cx = (ch["T7"][0] + ch["T8"][0]) / 2
    cy = (ch["Fpz"][1] + ch["Oz"][1]) / 2
    cz = float(np.mean([v[2] for v in hz]))
    rad = float(np.mean([np.linalg.norm(v[:2] - [cx, cy]) for v in hz]))
    return mont, (float(cx), float(cy), cz, rad)


OUTSIDE_HEAD = ("A1", "A2")  # earlobes: below the horizon, not shown in topographies


def _label_sensors(ax, info, sphere, show_names=True, highlight=None, size=7.5):
    """Channel names just above the sensor dots; the highlighted channel in bold with a ring."""
    try:
        from mne.channels.layout import _find_topomap_coords
        xy = _find_topomap_coords(info, picks=list(range(len(info.ch_names))), sphere=sphere)
    except Exception:
        return
    for (x, y), n in zip(xy, info.ch_names):
        hi = n == highlight
        if show_names or hi:
            ax.text(x, y + 0.0045, n, ha="center", va="bottom", zorder=12,
                    fontsize=size + (2 if hi else 0), fontweight="bold" if hi else "normal",
                    color="#000" if hi else "#222",
                    bbox=dict(boxstyle="round,pad=0.12", fc=(1, 1, 1, 0.75), ec="none") if hi else None)
        if hi:
            ax.plot(x, y, "o", ms=11, mfc="none", mec="#000", mew=2.2, zorder=11)


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _r(a, nd=2):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.file = None
        self.sphere = None
        self.raw = None          # EEG only, Pz added as flat reference channel, montage set
        self.clean = None
        self.clean_cfg = None
        self.ica = None
        self.ica_labels = None
        self.ica_base = None     # cleaned data before ICA (average ref) for re-applying
        self.events = None       # (n,3) sample events of the tones
        self.marker_info = None
        self.epochs = None
        self.epoch_cfg = None
        self.stats = None

    # ------------------------------------------------------------------ load
    def list_datasets(self, base):
        out = []
        for d in base:
            if os.path.isdir(d):
                for f in sorted(os.listdir(d)):
                    if f.lower().endswith((".edf", ".set", ".bdf", ".vhdr", ".fif")):
                        out.append(os.path.abspath(os.path.join(d, f)))
        return out

    def load(self, path):
        self.reset()
        ext = os.path.splitext(path)[1].lower()
        if ext == ".edf" or ext == ".bdf":
            raw = mne.io.read_raw_edf(path, preload=True) if ext == ".edf" else mne.io.read_raw_bdf(path, preload=True)
        elif ext == ".set":
            raw = mne.io.read_raw_eeglab(path, preload=True)
        elif ext == ".vhdr":
            raw = mne.io.read_raw_brainvision(path, preload=True)
        else:
            raw = mne.io.read_raw_fif(path, preload=True)
        mapping = {c: _clean_name(c) for c in raw.ch_names}
        # avoid duplicates after renaming
        if len(set(mapping.values())) == len(mapping):
            raw.rename_channels(mapping)

        # markers: annotations first, otherwise trigger channel
        ann = [(a["onset"], str(a["description"]).strip()) for a in raw.annotations
               if str(a["description"]).strip().lower() not in ("boundary", "bad", "edge")]
        if not ann:
            trig = [c for c in raw.ch_names if c.upper() == "TRIGGER"]
            if trig:
                ev = mne.find_events(raw, stim_channel=trig[0], consecutive=False, shortest_event=1)
                ann = [(s / raw.info["sfreq"], str(v)) for s, _, v in ev]
        self.markers_all = ann

        eeg = [c for c in raw.ch_names if c.upper() not in NON_EEG]
        self.non_eeg = [c for c in raw.ch_names if c not in eeg]
        raw = raw.copy().pick(eeg)
        raw.set_channel_types({c: "eeg" for c in raw.ch_names})
        if HW_REF not in raw.ch_names:
            raw = mne.add_reference_channels(raw, HW_REF, copy=True)
        mont, self.sphere = _montage()
        known = [c for c in raw.ch_names if c in mont.ch_names]
        unknown = [c for c in raw.ch_names if c not in mont.ch_names]
        if unknown:
            raw.drop_channels(unknown)
        raw.set_montage(mont, on_missing="ignore")
        order = [c for c in DISPLAY_ORDER if c in raw.ch_names] + \
                [c for c in raw.ch_names if c not in DISPLAY_ORDER]
        raw.reorder_channels(order)
        raw.set_annotations(None)
        self.raw = raw
        self.file = path

        counts = Counter(d for _, d in ann)
        return {
            "file": os.path.basename(path),
            "sfreq": raw.info["sfreq"],
            "duration": raw.times[-1],
            "ch_names": raw.ch_names,
            "non_eeg": self.non_eeg,
            "dropped_unknown": unknown,
            "markers": {k: v for k, v in counts.most_common()},
            "default_marker": counts.most_common(1)[0][0] if counts else None,
            "events": [[round(t, 4), d] for t, d in ann],
        }

    # ------------------------------------------------------------- windows
    def window(self, t0, dur, demean=True, max_pts=4000):
        sf = self.raw.info["sfreq"]
        n = self.raw.n_times
        s0 = int(max(0, min(n - 1, round(t0 * sf))))
        s1 = int(max(s0 + 2, min(n, round((t0 + dur) * sf))))
        step = max(1, int(np.ceil((s1 - s0) / max_pts)))

        def grab(r):
            x = r.get_data(start=s0, stop=s1) * 1e6
            if demean:
                x = x - x.mean(axis=1, keepdims=True)
            return x[:, ::step]

        out = {"t0": s0 / sf, "dt": step / sf, "ch_names": self.raw.ch_names,
               "raw": [_r(c, 1) for c in grab(self.raw)], "clean": None, "bads": []}
        if self.clean is not None:
            xc = grab(self.clean)
            m = {c: i for i, c in enumerate(self.clean.ch_names)}
            out["clean"] = [(_r(xc[m[c]], 1) if c in m else None) for c in self.raw.ch_names]
            out["bads"] = self.clean_cfg.get("bads", [])
        return out

    # ------------------------------------------------------------- cleaning
    def suggest_bads(self, hp=0.5, lp=30.0, z=4.0):
        """Robust bad-channel suggestion: per 2-s segment std and neighbour correlation,
        medians across segments (so blinks or brief artefacts do not flag a channel)."""
        r = self.raw.copy().filter(hp, lp, picks="all", verbose=False)
        chans = [c for c in r.ch_names if c != HW_REF]
        x = r.get_data(picks=chans) * 1e6
        sf = r.info["sfreq"]
        L = int(2 * sf)
        nseg = x.shape[1] // L
        seg = x[:, :nseg * L].reshape(len(chans), nseg, L)
        sd = np.median(seg.std(axis=2), axis=1)
        lv = np.log(sd + 1e-9)
        med = np.median(lv)
        mad = np.median(np.abs(lv - med)) * 1.4826 + 1e-9
        zs = (lv - med) / mad
        # neighbour correlation (3 nearest electrodes), median over segments
        pos = np.array([r.info["chs"][r.ch_names.index(c)]["loc"][:3] for c in chans])
        dist = np.linalg.norm(pos[:, None] - pos[None], axis=2)
        nn = np.argsort(dist, axis=1)[:, 1:4]
        cors = np.zeros((len(chans), nseg))
        for k in range(nseg):
            cc = np.corrcoef(seg[:, k, :])
            cors[:, k] = np.nanmean(np.abs(cc[np.arange(len(chans))[:, None], nn]), axis=1)
        mc = np.nanmedian(cors, axis=1)
        bad = [c for c, zz, m, s_ in zip(chans, zs, mc, sd)
               if abs(zz) > z or m < 0.35 or s_ < 0.5]
        return {"bads": bad,
                "details": {c: {"robust_z": round(float(zz), 2), "neigh_corr": round(float(m), 2),
                                "median_sd_uV": round(float(s_), 1)}
                            for c, zz, m, s_ in zip(chans, zs, mc, sd)}}

    def run_clean(self, cfg):
        hp = float(cfg.get("hp") or 0)
        lp = float(cfg.get("lp") or 0)
        notch = bool(cfg.get("notch"))
        notch_f = float(cfg.get("notch_freq") or 50)
        ref = cfg.get("ref", "ears")
        bads = [b for b in cfg.get("bads", []) if b in self.raw.ch_names and b != HW_REF]
        interp = bool(cfg.get("interpolate", True))
        use_ica = bool(cfg.get("ica"))
        log = []

        r = self.raw.copy()
        if notch:
            r.notch_filter([notch_f], picks="all")
            log.append(f"Notch {notch_f:g} Hz")
        if hp > 0 or lp > 0:
            r.filter(hp if hp > 0 else None, lp if lp > 0 else None, picks="all")
            log.append(f"Band-pass {hp:g}-{lp:g} Hz (FIR, zero-phase)")
        r.info["bads"] = list(bads)
        if bads and interp:
            r.interpolate_bads(reset_bads=True, origin="auto")
            log.append("Interpolated (spherical spline): " + ", ".join(bads))
        elif bads:
            r.drop_channels(bads)
            log.append("Dropped bad channels: " + ", ".join(bads))

        ica_out = None
        if use_ica:
            ica_out = self._fit_ica(r, cfg, log)
            r = self.ica_base.copy()
            self.ica.apply(r, exclude=self.ica.exclude)
            log.append(f"ICA: removed components {self.ica.exclude}")
        r = self._apply_ref(r, ref, log)
        self.clean = r
        self.clean_cfg = dict(cfg, bads=bads, ref=ref)
        self.epochs = None
        self.stats = None
        return {"log": log, "ica": ica_out, "ch_names": r.ch_names}

    def _apply_ref(self, r, ref, log):
        if ref == "ears" and all(c in r.ch_names for c in ("A1", "A2")):
            r.set_eeg_reference(["A1", "A2"])
            log.append("Re-referenced to linked ears (A1+A2)/2")
        elif ref == "average":
            r.set_eeg_reference("average")
            log.append("Re-referenced to common average")
        else:
            if HW_REF in r.ch_names:
                r.set_eeg_reference([HW_REF])
            log.append("Kept hardware reference Pz")
        return r

    def _fit_ica(self, r, cfg, log):
        n_comp = int(cfg.get("ica_n") or 15)
        base = r.copy().set_eeg_reference("average")
        self.ica_base = base
        fit = self.raw.copy()
        fit.info["bads"] = []
        if cfg.get("bads") and cfg.get("interpolate", True):
            fit.info["bads"] = [b for b in cfg["bads"] if b in fit.ch_names]
            fit.interpolate_bads(reset_bads=True)
        elif cfg.get("bads"):
            fit.drop_channels([b for b in cfg["bads"] if b in fit.ch_names])
        fit.filter(1.0, min(100.0, fit.info["sfreq"] / 2 - 1), picks="all")
        fit.set_eeg_reference("average")
        rank = len(fit.ch_names) - 1 - len(cfg.get("bads") or [])
        n_comp = max(2, min(n_comp, rank))
        ica = mne.preprocessing.ICA(n_components=n_comp, method="infomax",
                                    fit_params=dict(extended=True), random_state=97, max_iter="auto")
        ica.fit(fit, decim=2)
        labels, probs = None, None
        try:
            from mne_icalabel import label_components
            res = label_components(fit, ica, method="iclabel")
            labels, probs = res["labels"], res["y_pred_proba"]
            thr = float(cfg.get("ica_thresh") or 0.8)
            ica.exclude = [i for i, (l, p) in enumerate(zip(labels, probs))
                           if l not in ICA_HIDE and p >= thr]
            log.append(f"ICA ({n_comp} comps, extended infomax) + ICLabel; auto-excluded p>={thr:g}")
        except Exception as e:  # ICLabel optional
            ica.exclude = []
            log.append(f"ICA ({n_comp} comps); ICLabel unavailable: {e}")
        self.ica = ica
        self.ica_labels = (labels, probs)
        return self._ica_summary(fit)

    def _ica_summary(self, fit):
        ica = self.ica
        labels, probs = self.ica_labels
        comps = []
        maps = ica.get_components()
        src = ica.get_sources(fit).get_data()
        sf = fit.info["sfreq"]
        seg = slice(int(60 * sf), int(70 * sf))
        for i in range(ica.n_components_):
            fig, axs = plt.subplots(1, 2, figsize=(4.6, 1.7), gridspec_kw={"width_ratios": [1, 2.2]})
            self._topomap(axs[0], maps[:, i], fit.info, contours=0, sensors=True)
            tt = np.arange(src.shape[1])[seg] / sf
            axs[1].plot(tt, src[i, seg], lw=0.6, color="#333")
            axs[1].set_yticks([])
            axs[1].set_xlabel("s", fontsize=7)
            axs[1].tick_params(labelsize=7)
            for s in ("top", "right", "left"):
                axs[1].spines[s].set_visible(False)
            fig.tight_layout()
            comps.append({"idx": i, "img": _png(fig),
                          "label": labels[i] if labels else "",
                          "prob": round(float(probs[i]), 2) if probs is not None else None})
        return {"components": comps, "exclude": list(ica.exclude)}

    def apply_ica(self, exclude):
        if self.ica is None:
            raise RuntimeError("Run cleaning with ICA first.")
        self.ica.exclude = sorted(int(i) for i in exclude)
        r = self.ica_base.copy()
        self.ica.apply(r, exclude=self.ica.exclude)
        log = [f"ICA: removed components {self.ica.exclude}"]
        r = self._apply_ref(r, self.clean_cfg.get("ref", "ears"), log)
        self.clean = r
        self.epochs = None
        self.stats = None
        return {"log": log}

    # -------------------------------------------------------------- epochs
    def make_epochs(self, cfg):
        src = self.clean if self.clean is not None else self.raw
        sf = src.info["sfreq"]
        marker = cfg.get("marker") or Counter(d for _, d in self.markers_all).most_common(1)[0][0]
        min_isi = float(cfg.get("min_isi") or 0)
        delay = float(cfg.get("trig_delay") or 0)
        ts = sorted(t for t, d in self.markers_all if d == str(marker))
        keep, last = [], -1e9
        for t in ts:
            if t - last >= min_isi:
                keep.append(t)
                last = t
        n_dbl = len(ts) - len(keep)
        samp = np.round((np.array(keep) + delay) * sf).astype(int)
        events = np.c_[samp, np.zeros_like(samp), np.ones_like(samp)]
        tmin, tmax = float(cfg["tmin"]), float(cfg["tmax"])
        bl = cfg.get("baseline")
        baseline = (float(bl[0]), float(bl[1])) if bl else None
        ep = mne.Epochs(src, events, event_id={"tone": 1}, tmin=tmin, tmax=tmax,
                        baseline=baseline, preload=True, reject=None, flat=None,
                        reject_by_annotation=False, picks="all")
        self.epochs = ep
        self.epoch_cfg = dict(cfg, marker=marker)
        self.stats = None
        isi = np.diff(keep) if len(keep) > 1 else np.array([0])
        return {"n_epochs": len(ep), "n_markers": len(ts), "n_double": n_dbl,
                "n_outside": len(keep) - len(ep), "marker": marker,
                "times": _r(ep.times * 1000, 2), "ch_names": ep.ch_names,
                "source": "cleaned" if self.clean is not None else "RAW (not cleaned)",
                "isi": {"median": round(float(np.median(isi)), 3), "min": round(float(isi.min()), 3),
                        "max": round(float(isi.max()), 3)}}

    def epoch_window(self, start, n):
        ep = self.epochs
        start = int(max(0, min(len(ep) - 1, start)))
        stop = int(min(len(ep), start + max(1, n)))
        x = ep.get_data(item=slice(start, stop)) * 1e6  # (e, ch, t)
        return {"start": start, "stop": stop, "n_total": len(ep), "times": _r(ep.times * 1000, 2),
                "ch_names": ep.ch_names,
                "data": [[_r(x[e, c], 1) for c in range(x.shape[1])] for e in range(x.shape[0])]}

    def _topomap(self, ax, values, info, labels=False, mask=None, highlight=None, **kw):
        """plot_topomap with the EEGLAB-style head circle, earlobe channels left out."""
        keep = [i for i, c in enumerate(info.ch_names) if c not in OUTSIDE_HEAD]
        info2 = mne.pick_info(info, keep)
        if mask is not None:
            kw["mask"] = np.asarray(mask)[keep]
        im, cn = mne.viz.plot_topomap(np.asarray(values)[keep], info2, axes=ax, show=False,
                                      cmap="RdBu_r", sphere=self.sphere, **kw)
        if labels or highlight:
            _label_sensors(ax, info2, self.sphere, show_names=labels, highlight=highlight)
        return im, cn

    def _ref_channels(self):
        ref = (self.clean_cfg or {}).get("ref", "pz") if self.clean is not None else "pz"
        if ref == "ears":
            return ["A1", "A2"]
        if ref == "average":
            return []
        return [HW_REF]

    def auto_mark(self, thresh):
        ep = self.epochs
        picks = [c for c in ep.ch_names if c not in self._ref_channels()]
        x = ep.get_data(picks=picks) * 1e6
        bad = np.where(np.abs(x).max(axis=(1, 2)) > float(thresh))[0]
        return {"rejected": bad.tolist()}

    def _kept(self, rejected):
        rej = set(int(i) for i in (rejected or []))
        return [i for i in range(len(self.epochs)) if i not in rej]

    # ----------------------------------------------------------------- ERP
    def erp(self, cfg):
        ep = self.epochs
        keep = self._kept(cfg.get("rejected"))
        if len(keep) < 2:
            raise RuntimeError("Need at least 2 kept epochs.")
        picks = [c for c in ep.ch_names if c not in self._ref_channels()]
        x = ep.get_data(item=keep, picks=picks) * 1e6
        t = ep.times * 1000
        ch = cfg.get("channel", "Cz")
        if ch not in picks:
            ch = picks[0]
        ic = picks.index(ch)
        y = x[:, ic, :]
        m = y.mean(0)
        sem = y.std(0, ddof=1) / np.sqrt(len(keep))
        w1, w2 = cfg.get("winN1", [70, 150]), cfg.get("winP2", [120, 260])
        i1 = np.where((t >= w1[0]) & (t <= w1[1]))[0]
        i2 = np.where((t >= w2[0]) & (t <= w2[1]))[0]
        k1 = i1[np.argmin(m[i1])]
        k2 = i2[np.argmax(m[i2])]
        warn = []
        if k1 in (i1[0], i1[-1]):
            warn.append("N1 at the edge of its search window")
        if k2 in (i2[0], i2[-1]):
            warn.append("P2 at the edge of its search window")
        erp_all = x.mean(0)
        info = ep.copy().pick(picks).info
        topos = []
        lim = 0
        vals = []
        for k in (k1, k2):
            sel = np.abs(t - t[k]) <= 10
            vals.append(erp_all[:, sel].mean(1))
        lim = max(np.abs(np.r_[vals[0], vals[1]]).max(), 1e-3)
        for name, k, v in (("N1", k1, vals[0]), ("P2", k2, vals[1])):
            fig, ax = plt.subplots(figsize=(3.2, 3.0))
            im, _ = self._topomap(ax, v, info, labels=True, highlight=ch, vlim=(-lim, lim), sensors="k.",
                                  contours=6)
            ax.set_title(f"{name} ({t[k]:.0f} ms, ±10 ms)", fontsize=10)
            cb = fig.colorbar(im, ax=ax, shrink=0.7)
            cb.set_label("µV")
            topos.append(_png(fig))
        return {"times": _r(t, 2), "ch_names": picks, "channel": ch, "n": len(keep),
                "butterfly": [_r(c, 2) for c in erp_all], "mean": _r(m, 3), "sem": _r(sem, 3),
                "N1": {"t": round(float(t[k1]), 1), "a": round(float(m[k1]), 2)},
                "P2": {"t": round(float(t[k2]), 1), "a": round(float(m[k2]), 2)},
                "topos": topos, "warnings": warn}

    # --------------------------------------------------------------- stats
    def run_stats(self, cfg):
        ep = self.epochs
        keep = self._kept(cfg.get("rejected"))
        mode = cfg.get("mode", "1d")
        n_perm = int(cfg.get("n_perm") or 1000)
        p_form = float(cfg.get("p_cluster") or 0.05)
        alpha = float(cfg.get("alpha") or 0.05)
        tail = int(cfg.get("tail") or 0)
        t = ep.times * 1000
        tw = cfg.get("twin") or [0, t[-1]]
        tsel = (t >= float(tw[0])) & (t <= float(tw[1]))
        picks = [c for c in ep.ch_names if c not in self._ref_channels()]
        x = ep.get_data(item=keep, picks=picks)[:, :, tsel] * 1e6  # (n, ch, time)
        tt = t[tsel]
        n = x.shape[0]
        df = n - 1
        thr = sstats.t.ppf(1 - p_form / (2 if tail == 0 else 1), df)
        if tail == -1:
            thr = -thr
        if mode == "1d":
            ch = cfg.get("channel", "Cz")
            if ch not in picks:
                ch = picks[0]
            X = x[:, picks.index(ch), :]
            adj = None
            chans = [ch]
        else:
            X = np.transpose(x, (0, 2, 1))  # (n, time, ch)
            info = ep.copy().pick(picks).info
            adj, _ = mne.channels.find_ch_adjacency(info, "eeg")
            chans = picks
        T, clusters, pvals, H0 = mne.stats.permutation_cluster_1samp_test(
            X, threshold=thr, n_permutations=n_perm, tail=tail, adjacency=adj,
            out_type="mask", seed=42, n_jobs=1, verbose=False)
        def _m(c):
            m = np.zeros(T.shape, dtype=bool)
            m[c] = True
            return m
        clusters = [_m(c) for c in clusters]
        if mode == "1d":
            T2 = T[None, :]
            masks = [c[None, :] for c in clusters]
        else:
            T2 = T.T  # (ch, time)
            masks = [c.T for c in clusters]
        masses = [float(T2[mk].sum()) for mk in masks]
        order = np.argsort([-abs(v) for v in masses])[:60]
        label = -np.ones(T2.shape, dtype=int)
        cl = []
        for new_id, k in enumerate(order):
            mk = masks[k]
            label[mk & (label < 0)] = new_id
            ti = np.where(mk.any(0))[0]
            ci = np.where(mk.any(1))[0]
            cl.append({"id": new_id, "mass": round(masses[k], 1), "p": round(float(pvals[k]), 4),
                       "sig": bool(pvals[k] < alpha), "sign": "+" if masses[k] > 0 else "-",
                       "t_start": round(float(tt[ti[0]]), 1), "t_end": round(float(tt[ti[-1]]), 1),
                       "channels": [chans[i] for i in ci], "size": int(mk.sum())})
        self.stats = {"mode": mode, "T": T2, "masks": [masks[k] for k in order], "times": tt,
                      "chans": chans, "keep": keep, "cl": cl, "picks": picks}
        crit = float(np.quantile(np.abs(H0) if tail == 0 else H0 * (1 if tail == 1 else -1), 1 - alpha))
        return {"mode": mode, "times": _r(tt, 2), "chans": chans, "T": [_r(r, 2) for r in T2],
                "label": label.tolist(), "clusters": cl, "H0": _r(H0, 2), "crit": round(crit, 1),
                "threshold": round(float(thr), 3), "n": n, "df": df, "n_perm": n_perm, "alpha": alpha,
                "tail": tail}

    def cluster_detail(self, cid):
        s = self.stats
        c = s["cl"][int(cid)]
        mk = s["masks"][int(cid)]
        T = s["T"]
        tt = s["times"]
        ti = np.where(mk.any(0))[0]
        Tm = np.where(mk, np.abs(T), 0)
        ci, tk = np.unravel_index(np.argmax(Tm), T.shape)
        peak_ch = s["chans"][ci]
        ep = self.epochs
        t_full = ep.times * 1000
        y = ep.get_data(item=s["keep"], picks=[peak_ch])[:, 0, :] * 1e6
        out = {"cluster": c, "peak_channel": peak_ch, "peak_t": round(float(tt[tk]), 1),
               "peak_T": round(float(T[ci, tk]), 2), "times": _r(t_full, 2),
               "mean": _r(y.mean(0), 3), "sem": _r(y.std(0, ddof=1) / np.sqrt(len(y)), 3),
               "topo": None, "chan_mean": None}
        if s["mode"] == "2d":
            chs = [s["chans"][i] for i in np.where(mk.any(1))[0]]
            yy = ep.get_data(item=s["keep"], picks=chs).mean(1) * 1e6
            out["chan_mean"] = {"mean": _r(yy.mean(0), 3),
                                "sem": _r(yy.std(0, ddof=1) / np.sqrt(len(yy)), 3), "n_ch": len(chs)}
            tmean = T[:, ti].mean(1)
            info = ep.copy().pick(s["picks"]).info
            lim = max(np.abs(tmean).max(), 1e-3)
            fig, ax = plt.subplots(figsize=(3.4, 3.1))
            im, _ = self._topomap(ax, tmean, info, mask=mk.any(1), highlight=peak_ch, vlim=(-lim, lim),
                                  mask_params=dict(marker="o", markerfacecolor="k",
                                                   markeredgecolor="w", markersize=7),
                                  contours=6)
            ax.set_title(f"Cluster {c['id']}: mean t, {c['t_start']:.0f}-{c['t_end']:.0f} ms",
                         fontsize=9)
            cb = fig.colorbar(im, ax=ax, shrink=0.7)
            cb.set_label("t")
            out["topo"] = _png(fig)
        return out


SESSION = Session()
