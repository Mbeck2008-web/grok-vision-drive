# Live RL good/bad tag overlay

Start the supervisor with display-only RL tagging:

    python -m python.run_vision --viz --rl-live-tags

Open the separate RL View to show the same live tag:

    python scripts/rl_view.py --live-tags

The supervisor publishes only new tag events to gvd_rl_live_tag.json in the GVD
docs directory. Use --rl-tags-file PATH on the supervisor and --live-tags PATH
on RL View to choose another file. The feature is off by default and does not
start training or change actuation.

Bad, non-ideal, and critical events use the existing 39 directional labels from
python/rl/label_taxonomy.py and appear in red. Green events use the display-only
positive labels defined in GOOD_LABELS in python/viz/rl_live_tags.py:
clean_lane_keep, safe_following_gap, smooth_stop, smooth_left_turn,
smooth_right_turn, and smooth_cruising.

Non-ideal mistakes must occur on two consecutive classified samples; bad and
critical mistakes appear immediately. A positive tag requires one second of
consistent good driving (half a second after a smooth stop). The current tag
remains until another event arrives. Recorded RL View timelines show the most
recent tag up to the selected frame.

The sidecar is written atomically by a background thread. If the disk is slow,
only the latest unwritten tag is kept, so publishing does not block the supervisor
loop. Failed writes are retried every half second.
