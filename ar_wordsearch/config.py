"""All tunable values in one place (so they can be experimented with and justified)."""
from dataclasses import dataclass


@dataclass
class Config:
    # ---------------- T1: pipeline / preprocessing ----------------
    request_width: int = 1280          # requested capture size (target: 15 FPS @ 1280x720)
    request_height: int = 720
    proc_width: int = 640              # width of the small working copy (step 2)
    gauss_ksize: int = 5               # step 3 filters
    median_ksize: int = 5
    bilateral_d: int = 7
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0
    adaptive_block: int = 31           # step 4 (odd)
    adaptive_C: int = 10

    # ---------------- T2: grid detection ----------------
    edge_method: str = "adaptive"      # "adaptive" | "canny"  (step 5)
    blur_ksize: int = 5
    canny_low: int = 50
    canny_high: int = 150
    close_ksize: int = 5               # morphological closing kernel
    approx_eps_ratios: tuple = (0.02, 0.035, 0.05)   # epsilon = ratio * perimeter
    max_candidates: int = 8            # largest contours examined
    min_quad_area_ratio: float = 0.03  # step 10: quad area / small-image area (0.08 rejected far-away sheets)
    max_quad_area_ratio: float = 0.95
    aspect_range: tuple = (0.40, 2.50) # step 10: image width/height of the quad (perspective squeezes a tilted sheet)
    angle_range: tuple = (35.0, 145.0) # interior angles in degrees
    refine_corners: bool = True        # sub-pixel line fitting on the frame lines (step 6)
    refine_max_shift: float = 12.0     # reject refinement that moves a corner more than this (full-res px)
    warp_size: int = 800               # step 7: provisional warp (rows/cols counting) is warp_size x warp_size
    cell_px: int = 64                  # final warp has square cells of cell_px x cell_px (cols*cp x rows*cp)
    max_valid_candidates: int = 4      # candidates scored by letter regularity (paper edge vs grid frame)
    trim_ratio: float = 0.03           # border (fraction of warp_size) ignored: frame line
    min_cells: int = 8                 # step 8: allowed grid size 8x8 .. 16x16
    max_cells: int = 16
    letter_fill: float = 0.65          # typical letter width / cell pitch
    min_layout_score: float = 0.45     # comb-score threshold for a valid periodic profile
    min_letter_blobs: int = 32         # step 10: minimum letter-like blobs inside the frame

    # ---------------- T3: letters / search ----------------
    patch_size: int = 32               # step 11: normalised letter size
    patch_box: int = 28                # letter is fitted into this box inside the patch
    keep_aspect: bool = True           # True: fit letter in the box keeping proportions (stretching makes 'I' a flat block)
    cell_threshold: str = "otsu"       # letter binarisation: "otsu" | "adaptive"
    cell_adaptive_C: int = 8
    read_denoise: str = "none"          # filter applied to the warped grid before reading: none|gaussian|median|bilateral
    cell_inset: float = 0.08           # fraction of the cell cropped on every side
    min_letter_area_ratio: float = 0.02
    template_source: str = "both"     # "ttf" (TrueType, templates_ttf.npz) | "hershey" (cv.putText) | "both"
    template_fonts: tuple = ("SIMPLEX", "DUPLEX", "TRIPLEX", "COMPLEX")
    template_thicknesses: tuple = (3, 5)   # at fontScale 3
    template_width_scales: tuple = (1.0,)       # optional extra width variants (tested: they hurt)
    hole_penalty: float = 0.10         # step 14 auxiliary features
    aspect_penalty: float = 0.10
    aspect_tolerance: float = 1.6      # ratio beyond which the aspect penalty applies
    use_aux_features: bool = False  # off by default: lowered accuracy on degraded frames (see AI_LOG)
    refine_top: int = 26               # letters re-scored with all templates (speed)
    vote_refine_top: int = 6           # per-frame reads (T4 voting/checks): fewer letters re-scored, keeps the video fluid
    orient_sample_cells: int = 36      # cells used for the cheap orientation pre-score
    orient_conf_margin: float = 0.08   # step 15: rotations within this of the best are decided by search
    low_conf_thresh: float = 0.75      # step 17: cells below this may be substituted
    max_subs: int = 2                  # step 17: max substituted letters per word
    min_word_len: int = 2

    # ---------------- T4: tracking / state machine / robustness ----------------
    lk_max_points: int = 220           # Lucas-Kanade features seeded inside the grid
    lk_quality: float = 0.01
    lk_min_distance: int = 7
    lk_win: int = 21
    lk_levels: int = 3
    lk_fb_thresh: float = 1.5          # forward-backward check (px on the small image)
    ransac_thresh: float = 3.0         # findHomography RANSAC threshold (px, full resolution)
    min_track_points: int = 12         # fewer inliers than this => paper lost
    reseed_ratio: float = 0.80         # more than 20% of the reference points lost => Full Detection
    reproj_err_max: float = 4.0        # mean reprojection error of the inliers (px) above which => Full Detection
    redetect_cooldown: int = 8         # frames between two Full Detections triggered by tracking quality
    verify_every: int = 45             # periodic Full Detection to remove drift (only when not occluded)
    adopt_err: float = 1.5             # adopt the detection pose if it differs from the tracked one by more (px)
    max_pose_jump: float = 0.35        # detection farther than this (x quad diagonal) from the tracked pose is ignored
    stable_speed: float = 3.0          # px/frame (mean corner displacement) below which the sheet is "still"
    sharp_ratio: float = 0.6           # Laplacian variance relative to the recent best: below => motion blur
    sharp_history: int = 40
    lock_frames: int = 6               # consecutive still+sharp frames before reading
    small_cell_px: int = 16            # cell size of the small canvas used for sharpness / occlusion
    votes_needed: int = 3              # frames that must agree before a cell is trusted
    vote_budget_ms: float = 22.0       # reading time per frame during READ (keeps the video fluid)
    read_timeout: int = 400            # frames; finalise READ with what we have
    read_normalize: bool = True        # background (illumination) normalisation before reading
    vote_cap: int = 24                 # votes per cell are halved above this (adapts to lighting changes)
    switch_margin: int = 2             # a cell letter changes only if another letter leads by this many votes
    check_every: int = 30              # TRACK: frames between re-read samples (paper replacement check)
    check_sample: int = 16             # cells sampled per check
    replace_mismatch: float = 0.5      # fraction of sampled cells that disagree => another sheet
    replace_checks: int = 2            # consecutive bad checks before declaring "replaced"
    occ_cell_frac: float = 0.30        # a cell is occluded if this fraction of it is foreground
    occ_stop_frac: float = 0.25        # more occluded cells than this => keep tracking, do NOT read
    occ_thresh: float = 0.22           # colour log-distance to the reference above which a pixel is 'covered'
    occ_blur: float = 2.2              # soften letters before comparing (tilt / resampling changes their sharpness)
    occ_ref_lr: float = 0.02           # how fast the clean reference follows slow lighting changes
    mog_warmup: int = 15               # frames used to learn the clean sheet
    lost_grace: int = 15               # frames in LOST trying to recover before going back to SEARCH
    recover_tol: float = 0.35          # LOST recovery: corner distance tolerance (x quad diagonal)

    # ---------------- T5: AR overlay ----------------
    line_alpha: float = 0.55
    line_width_frac: float = 0.55      # line thickness as a fraction of the cell size
    smooth_min_alpha: float = 0.30     # pose smoothing (1.0 = none); adapts to the speed
    smooth_speed: float = 6.0          # px/frame at which smoothing is switched off (no lag when moving fast)
