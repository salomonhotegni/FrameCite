"""FrameCite's local, dependency-free visual theme and interface copy."""

import gradio as gr


def app_theme():
    return gr.themes.Base(
        primary_hue="teal",
        secondary_hue="slate",
        neutral_hue="slate",
        font=["Segoe UI", "system-ui", "sans-serif"],
        font_mono=["Consolas", "monospace"],
        radius_size="lg",
    ).set(
        body_background_fill="#f4f7f8",
        body_background_fill_dark="#0b141a",
        button_primary_background_fill="#0f766e",
        button_primary_background_fill_hover="#115e59",
        button_primary_text_color="white",
        button_primary_background_fill_dark="#0f766e",
        button_primary_background_fill_hover_dark="#115e59",
        button_primary_text_color_dark="white",
        block_shadow="0 3px 16px rgb(15 23 42 / 0.04)",
        block_border_width="1px",
        input_border_color="*neutral_300",
        block_title_text_weight="600",
        button_large_padding="12px 20px",
    )


HERO = """
<header class="fc-hero">
  <div class="fc-brand"><span class="fc-logo" aria-hidden="true">▶</span>
    <span>FrameCite</span><span class="fc-brand-note">VIDEO KNOWLEDGE WORKSPACE</span></div>
  <div class="fc-hero-grid">
    <div><p class="fc-eyebrow">LESS SCRUBBING. MORE UNDERSTANDING.</p>
      <h1>Your videos.<br><span>Answers you can trace.</span></h1>
      <p class="fc-lead">Turn lectures, demos, and technical talks into a searchable library.
      Ask a question. Jump to the moment that explains it.</p>
      <div class="fc-tags"><span>Timestamped citations</span><span>Visual evidence</span>
      <span>Upload or link</span></div>
    </div>
    <div class="fc-visual" aria-hidden="true">
      <div class="fc-visual-top"><span>FROM VIDEO TO EVIDENCE</span><span>↗</span></div>
      <div class="fc-frames"><div><span>01</span><i class="fc-bars"></i></div>
        <div class="fc-play">▶</div><div><span>03</span><i class="fc-orbit"></i></div></div>
      <div class="fc-timeline"><i></i><b></b></div>
      <div class="fc-evidence-line"><span>↳</span> Every answer has a starting point.</div>
    </div>
  </div>
</header>
<div class="fc-steps" aria-label="How to use FrameCite">
  <div><b>01</b><span><strong>Add a video</strong><small>Upload a file or paste a link</small></span></div>
  <div><b>02</b><span><strong>Let it process</strong><small>We'll notify you when it's ready</small></span></div>
  <div><b>03</b><span><strong>Ask &amp; explore</strong><small>Follow citations to the evidence</small></span></div>
</div>
"""

EMPTY_ANSWER = """
<div class="fc-empty">
  <span class="fc-empty-icon" aria-hidden="true">↳</span>
  <h3>Start with a good question.</h3>
  <p>Your answer will appear here, with playable moments and frames<br>
  you can use to check the evidence.</p>
  <span class="fc-empty-hint">Select a ready video to get started</span>
</div>
"""

CSS = """
.gradio-container {max-width: 1240px !important; margin: auto; padding: 28px 32px 40px !important;}
.fc-hero {background: #102c32; color: #f1faf9; border: 1px solid #21464c;
    border-radius: 24px; padding: 28px 36px 36px; overflow: hidden;}
.fc-hero .fc-brand>span:nth-child(2) {color:#fff;}
.fc-hero .fc-visual-top span {color:#b5cdce;}
.fc-brand {display:flex; align-items:center; gap:12px; font-size:22px; font-weight:750; letter-spacing:-.5px;}
.fc-logo {display:grid; place-items:center; width:34px; height:34px; border-radius:10px;
    background:#91e1c4; color:#102c32; font-size:16px;}
.fc-brand-note {margin-left:auto; font-size:10px; letter-spacing:1.8px; color:#adcbc9; font-weight:600;}
.fc-hero-grid {display:grid; grid-template-columns:1.4fr 1fr; gap:36px; align-items:center; margin-top:32px;}
.fc-eyebrow {font-size:10px; font-weight:700; letter-spacing:2px; color:#91e1c4; margin:0 0 14px;}
.fc-hero h1 {font-size:clamp(30px, 4vw, 48px); line-height:1.12; letter-spacing:-1.8px; font-weight:700; margin:0; color:#fff;}
.fc-hero h1 span {color:#91e1c4;}
.fc-lead {max-width:480px; font-size:15px; line-height:1.7; color:#c1d5d6; margin:18px 0;}
.fc-tags {display:flex; gap:8px; flex-wrap:wrap;}
.fc-tags span {font-size:11px; border:1px solid #416167; border-radius:30px; padding:6px 10px; color:#d8e9e8;}
.fc-visual {border:1px solid #426166; border-radius:18px; padding:22px; background:#193940; transform:rotate(-2deg);}
.fc-visual-top {display:flex; justify-content:space-between; font-size:9px; letter-spacing:1.5px; color:#b5cdce;}
.fc-frames {display:flex; gap:9px; margin:25px 0; height:88px;}
.fc-frames>div {flex:1; border:1px solid #4b6e70; border-radius:9px; background:#244b50; position:relative; overflow:hidden;}
.fc-frames span {position:absolute; top:7px; left:8px; font-size:9px; color:#bbd5d2;}
.fc-frames .fc-play {display:grid; place-items:center; background:#91e1c4; color:#153d3d; font-size:26px;}
.fc-bars {display:block; position:absolute; bottom:17px; left:25%; width:10px; height:22px;
    background:#72baa8; box-shadow:16px -13px #a1d7ba,32px -5px #72baa8;}
.fc-orbit {position:absolute; border:1px solid #a1d7ba; border-radius:50%; width:40px; height:40px; top:28px; left:26%;}
.fc-orbit:after {content:''; position:absolute; border:1px solid #72baa8; border-radius:50%; width:30px; height:30px; left:13px; top:-8px;}
.fc-timeline {height:5px; border-radius:10px; background:#456166; position:relative;}
.fc-timeline i {display:block; height:5px; width:62%; background:#91e1c4; border-radius:10px;}
.fc-timeline b {position:absolute; width:10px; height:10px; border-radius:50%; background:#fff; top:-3px; left:62%;}
.fc-evidence-line {margin-top:19px; font-size:12px; color:#c8dedb;}
.fc-evidence-line span {color:#91e1c4; margin-right:8px;}
.fc-steps {display:grid; grid-template-columns:repeat(3,1fr); gap:16px; padding:25px 6px 20px;}
.fc-steps>div {display:flex; align-items:center; gap:12px;}
.fc-steps b {font-size:12px; color:var(--body-text-color); border:1px solid var(--border-color-primary); border-radius:50%; padding:10px;}
.fc-steps strong,.fc-steps small {display:block;}
.fc-steps strong {font-size:13px; color:var(--body-text-color); font-weight:650;}
.fc-steps small {font-size:12px; color:var(--body-text-color-subdued); margin-top:3px;}
#fc-tabs>.tab-nav {border-bottom:1px solid var(--border-color-primary); margin-bottom:22px; gap:8px;}
#fc-tabs>.tab-nav button {font-size:15px; font-weight:650; padding:12px 24px;}
#fc-tabs>.tab-nav button.selected {color:var(--color-accent); border-bottom:3px solid var(--color-accent);}
.fc-card {border:1px solid var(--border-color-primary) !important; border-radius:18px !important;
    background:var(--block-background-fill); padding:24px !important; gap:16px !important;}
.fc-card h3 {font-size:19px !important; letter-spacing:-.4px; margin-bottom:6px !important;}
.fc-card .prose p {color:var(--body-text-color-subdued); font-size:13px;}
#fc-upload {min-height:155px; border-style:dashed; border-radius:12px;}
#fc-status {margin-top:20px;}
#fc-library-heading {margin-top:24px;}
#fc-library-table {border-radius:14px; overflow:hidden;}
#fc-library-table table {font-size:13px;}
#fc-library-actions {margin-top:10px;}
#fc-cleanup {max-width:210px;}
#fc-confirm {border:1px solid #e9a7a7; border-radius:14px; padding:18px;}
#fc-question textarea {font-size:16px; line-height:1.65;}
#fc-answer {min-height:330px;}
#fc-answer p {font-size:15px; line-height:1.8;}
#fc-answer a {display:inline-block; color:var(--color-accent); font-weight:650; text-decoration:underline; text-underline-offset:3px;}
#fc-answer section {margin-top:24px; padding-top:20px; border-top:1px solid var(--border-color-primary); scroll-margin-top:24px;}
#fc-answer video {display:block; width:100%; max-width:640px; height:auto; border-radius:12px; margin:12px 0; background:#102c32;}
#fc-answer img {border-radius:8px; margin:4px; max-width:calc(50% - 8px); height:auto;}
.fc-empty {text-align:center; padding:55px 16px; color:var(--body-text-color-subdued);}
.fc-empty-icon {display:inline-grid; place-items:center; width:54px; height:54px; border-radius:16px;
    background:var(--background-fill-secondary); color:var(--color-accent); font-size:30px;}
.fc-empty h3 {margin:20px 0 8px; color:var(--body-text-color);}
.fc-empty p {font-size:14px !important;}
.fc-empty-hint {display:inline-block; font-size:12px; border:1px solid var(--border-color-primary); border-radius:25px; padding:7px 12px; margin-top:16px;}
.fc-footer {text-align:center; color:var(--body-text-color-subdued); font-size:12px; padding:24px 0 8px;}
.gradio-container button {transition:background-color .15s, box-shadow .15s;}
.gradio-container button:focus-visible,.gradio-container a:focus-visible {outline:3px solid #14b8a6; outline-offset:3px;}
@media(max-width:760px) {
    .gradio-container {padding:14px 12px 24px !important;}
    .fc-hero {padding:22px; border-radius:18px;}
    .fc-hero-grid {grid-template-columns:1fr; gap:24px; margin-top:24px;}
    .fc-visual {display:none;}
    .fc-brand-note {display:none;}
    .fc-steps {grid-template-columns:1fr; gap:14px; padding:22px 4px;}
    .fc-card {padding:18px !important; min-width: min(100%, 280px) !important;}
    #fc-tabs>.tab-nav button {padding:12px 18px;}
}
@media(prefers-reduced-motion:reduce) {.gradio-container * {transition:none !important;}}
"""
