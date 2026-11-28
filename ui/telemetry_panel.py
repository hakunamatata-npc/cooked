"""Judge Mode: live math & pipeline telemetry inspector."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QFormLayout, QFrame, QGridLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from core.auto_optimizer import PROFILE_LABELS
from core.imgutils import colorize_field, make_thumb, rotate90
from ui.camera_view import bgr_to_qimage


def _section(title: str) -> QLabel:
    lab = QLabel(title)
    lab.setObjectName("sectionTitle")
    return lab


class _Form(QFrame):
    def __init__(self, rows: list[tuple[str, str]]):
        super().__init__()
        self.setObjectName("card")
        self.form = QFormLayout(self)
        self.form.setContentsMargins(10, 8, 10, 8)
        self.form.setHorizontalSpacing(14)
        self.form.setVerticalSpacing(3)
        self.values: dict[str, QLabel] = {}
        for key, label in rows:
            v = QLabel("–")
            v.setObjectName("mono")
            v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            v.setWordWrap(True)
            name = QLabel(label)
            name.setObjectName("dim")
            self.form.addRow(name, v)
            self.values[key] = v

    def set(self, key: str, text):
        if key in self.values:
            self.values[key].setText(str(text))


class TelemetryPanel(QScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setMinimumWidth(360)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        lay.addWidget(_section("Live condition checker"))
        self.live = _Form([
            ("verdict", "Verdict"),
            ("sharpness", "Var(∇²I) sharpness"),
            ("luma", "μ<sub>Y</sub> page luminance"),
            ("glare", "Glare (Y ≥ 245)"),
            ("shadow", "3×3 shadow Δ"),
            ("tilt", "Perspective tilt"),
            ("coverage", "Page coverage"),
            ("motion", "mean|I<sub>t</sub> − I<sub>t−1</sub>|"),
            ("perf", "Checker / preview"),
        ])
        lay.addWidget(self.live)

        lay.addWidget(_section("Burst fusion (lucky imaging)"))
        self.burst = _Form([
            ("frames", "Frames"),
            ("gain", "Sharpness gain"),
            ("noise", "Noise σ (Immerkær)"),
            ("snr", "SNR gain"),
            ("align", "Alignment"),
        ])
        lay.addWidget(self.burst)

        lay.addWidget(_section("Inverse projection"))
        self.geo = _Form([
            ("detect", "Page detection"),
            ("evidence", "Verification"),
            ("aspect", "Recovered aspect"),
            ("size", "Output size"),
            ("fingers", "Fingers / hands"),
            ("lines", "Ruled / grid lines"),
            ("ai", "AI ink enhancer"),
        ])
        lay.addWidget(self.geo)

        lay.addWidget(_section("Auto-optimizer decision"))
        self.opt = _Form([
            ("profile", "Profile"),
            ("reason", "Why"),
            ("params", "Parameters"),
            ("content", "Content metrics"),
            ("search", "Search"),
        ])
        lay.addWidget(self.opt)

        lay.addWidget(_section("Pipeline timings"))
        self.timing = _Form([("t", "Per stage")])
        lay.addWidget(self.timing)

        lay.addWidget(_section("Pipeline stages"))
        stages = QFrame()
        stages.setObjectName("card")
        g = QGridLayout(stages)
        g.setContentsMargins(8, 8, 8, 8)
        self.stage_labels = []
        names = ["Raw burst frame", "Fused master", "Homography warp", "Illumination L(x,y)", "Final scan"]
        for i, name in enumerate(names):
            img = QLabel()
            img.setFixedSize(150, 112)
            img.setAlignment(Qt.AlignmentFlag.AlignCenter)
            img.setObjectName("thumb")
            cap = QLabel(("→ " if i else "") + name)
            cap.setObjectName("dim")
            g.addWidget(img, (i // 2) * 2, i % 2)
            g.addWidget(cap, (i // 2) * 2 + 1, i % 2)
            self.stage_labels.append(img)
        lay.addWidget(stages)
        lay.addStretch(1)
        self.setWidget(body)

    # ------------------------------------------------------------------ updates
    def update_live(self, report, fps: float):
        m = report.metrics
        f = self.live.set
        f("verdict", f"{report.code}  ({'GREEN' if report.all_ok else report.level})")
        if "sharpness_floor" in m:
            f("sharpness", f"{m['sharpness']:.0f}  (floor {m['sharpness_floor']:.0f})")
            f("luma", f"{m['luma']:.1f}  (min 70)")
            f("glare", f"{m['glare_pct']:.2f} %  (max 5 %)")
            f("shadow", f"{m['shadow_delta']:.0f} levels  ({m['shadow_rel']:.0%} rel)")
            f("tilt", f"{m['tilt_deg']:.1f}°  (max 30°)")
            f("coverage", f"{m['coverage']:.0%}  (min 35 %)" + ("  edge cut" if m.get("touching_border") else ""))
        else:
            for k in ("sharpness", "luma", "glare", "shadow", "tilt", "coverage"):
                f(k, "no page")
        f("motion", f"{m.get('motion', 0):.2f}  (max 4.5)  · page score {m.get('page_score', 0):.2f}")
        f("perf", f"{report.elapsed_ms:.1f} ms  ·  {fps:.0f} fps")

    def show_page(self, page):
        if page is None:
            return
        st = page.fusion_stats or {}
        b = self.burst.set
        if st.get("source") == "import":
            b("frames", "Imported photo (no burst)")
            for k in ("gain", "noise", "snr", "align"):
                b(k, "–")
        elif st:
            b("frames", f"Captured: {st['captured']} | Fused: Top {st['fused']} (kept {st['kept']})")
            b("gain", f"+{st['sharpness_gain_pct']:.0f} %  (best {st['best_sharpness']:.0f} vs burst mean {st['mean_sharpness']:.0f})")
            b("noise", f"{st['noise_sigma_ref']:.2f} → {st['noise_sigma_fused']:.2f}")
            b("snr", f"{st['snr_gain_db']:+.1f} dB measured  ({st['snr_theory_db']:.1f} dB = 10·log₁₀ N)")
            b("align", (", ".join(st.get("align_methods", [])) or "single frame")
              + f"\nstroke edges averaged over frames: {st.get('stroke_edges_averaged_pct', 0):.0f} %")
        det = page.warp_info.get("detect", {}) or {}
        mode = {"auto": "auto", "manual": "manual", "off": "off (whole picture)"}.get(page.crop_mode, page.crop_mode)
        self.geo.set("detect", f"crop {mode} · " + (f"{det.get('method')} · score {det.get('score', 0):.2f}"
                                                         f" of {det.get('hypotheses', '?')} hypotheses"
                                                         if page.detected else "no confident page"))
        if det.get("support") is not None:
            self.geo.set("evidence", f"edge+polarity support {det['support']:.2f} (min side {det['min_support']:.2f})"
                                     f"\npaper-like interior {det.get('paper_frac', 0):.0%} · "
                                     f"border sides {det.get('border_sides', 0)}")
        else:
            self.geo.set("evidence", "–")
        hi = page.hand_info or {}
        self.geo.set("fingers", f"{hi.get('finger_blobs', 0)} removed ({hi.get('finger_frac', 0):.1%} of page)"
                     if page.overrides.get("fingers", True) else "removal off")
        self.geo.set("lines", f"{page.lines_found} found · {page.overrides.get('lines', 'fade')}"
                              f" · stroke {page.overrides.get('stroke', 0) / 10:+.1f}px")
        ai = page.ai_info or {}
        extra = []
        if page.blur_sigma is not None:
            extra.append(f"blur σ {page.blur_sigma:.2f}px" + (" → RL deconvolved" if page.blur_sigma >= 0.6 else ""))
        sr = page.sr_info or {}
        if sr.get("frames"):
            extra.append(f"multi-frame SR from {sr['frames']} frames")
        if ai.get("ai") == "ink-net":
            self.geo.set("ai", f"InkNet on {ai['ai_res'][0]}×{ai['ai_res'][1]} px in {ai['ai_ms']:.0f} ms "
                               f"· strength {page.overrides.get('ai', 100)} %"
                               + ("\n" + " · ".join(extra) if extra else ""))
        else:
            self.geo.set("ai", str(ai.get("ai", "off")) + ("\n" + " · ".join(extra) if extra else ""))
        if page.warp_info.get("aspect"):
            snap = page.warp_info.get("snapped")
            self.geo.set("aspect", f"{page.warp_info['aspect']:.3f} via {page.warp_info.get('aspect_method')}"
                         + (f" → snapped {snap}" if snap else "")
                         + (f"  (f≈{page.warp_info['focal_px']:.0f}px)" if page.warp_info.get("focal_px") else ""))
        if page.warped is not None:
            extra = f" · deskewed {page.warp_info['deskew_deg']:+.1f}°" if page.warp_info.get("deskew_deg") else ""
            self.geo.set("size", f"{page.warped.shape[1]}×{page.warped.shape[0]} px{extra}")

        d = page.decision
        if d is not None:
            o = self.opt.set
            o("profile", PROFILE_LABELS[d.profile] + (" (auto)" if d.auto else " (manual)"))
            o("reason", d.reason)
            p = d.params
            o("params", f"γ {p.gamma:.2f} · illum {p.illum_strength:.2f} · CLAHE {p.clahe_clip:.2f}\n"
                        f"unsharp σ {p.unsharp_sigma:.2f} α {p.unsharp_amount:.2f} · bilateral {p.denoise_sigma:.0f}\n"
                        f"white P{p.white_pct:.0f} · Sauvola w {p.sauvola_window} k {p.sauvola_k:.2f}")
            m = d.metrics
            if m:
                o("content", f"ink {m['ink_density']:.1%} · ink R̃ {m['ink_reflectance_median']:.2f} · "
                             f"colour {m['color_ink_ratio']:.0%}\nshadow {m['shadow_strength']:.2f} · "
                             f"noise σ {m['noise_sigma']:.1f} · stroke {m['stroke_width_px']:.1f}px · "
                             f"lines {m['ruled_lines']}/{m['grid_lines']}")
            if d.search:
                best = max(d.search, key=lambda r: r["score"])
                o("search", f"{len(d.search)} candidates in {d.elapsed_ms:.0f} ms, best score {best['score']:.2f}")
        t = page.timings
        order = ["fusion_ms", "detect_ms", "warp_ms", "fingers_ms", "optimize_ms", "enhance_ms", "total_ms"]
        self.timing.set("t", "  ".join(f"{k[:-3]} {t[k]:.0f}" for k in order if k in t) + "  (ms)")

        stages = [page.reference, page.source, page.warped, colorize_field(page.illumination), page.result]
        for lab, img in zip(self.stage_labels, stages):
            th = make_thumb(rotate90(img, page.rotation) if img is not None and img is not page.reference
                            and img is not page.source else img, 300)
            if th is not None:
                pm = QPixmap.fromImage(bgr_to_qimage(th)).scaled(
                    lab.width(), lab.height(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                lab.setPixmap(pm)
