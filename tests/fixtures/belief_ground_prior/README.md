clip015_gt_main_crops_48x64.npz: the main-camera sector of the P16 belief
input strip (SceneNet scale 0.25, 48x64 RGB uint8, crops[i, 3, 48, 64]) for the
64 clip015 GT frames f = 11, 14, ..., 200 (P18 schedule), plus the 48x64
depth_hires valid mask of each frame (valid[i, 48, 64] bool). Derived from
/workspace/rv-preview-run/clips/clip015 with the P16 exp1 load_clip strip
builder. Used by scripts/test_belief_ground_prior.py (B24, P18 PR1).
