clip015_gt_slice.npz: depth ground truth for 16 evenly spaced frames of the
64-frame P18 schedule (frames f = 11, 14, ..., 200), using every row and column
of the 48x64 depth_hires grid. gt_cm is uint16 centimetres; 0 means invalid.
cameras holds the main camera from clip015/cameras.json.
The depth test feeds a seeded synthetic RGB input, because a zero-initialised
head predicts the ground prior for any image.
Used by scripts/test_belief_ground_prior.py (B24, P18 PR1).
The full 64-frame RGB and validity fixture used for the original before/after
trace remains in git history: git show cf8f961e:tests/fixtures/belief_ground_prior/clip015_gt_main_crops_48x64.npz
