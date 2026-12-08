| mutant | what | result | killed by | props that failed |
|---|---|---|---|---|
| X01_q_truncates | grid snap truncates | KILLED | hist+props | draw_valid, draw_no_float_noise, distribution |
| X02_day_lower_exclusive | < edge | KILLED | hist+props | stream_registry_recount, bucket_edges |
| X03_day_upper_inclusive | <= edge | KILLED | hist+props | stream_registry_recount, bucket_edges |
| X04_night_morning_edge | 5.0 edge | KILLED | hist+props | stream_registry_recount, bucket_edges |
| X05_density_none_edge | 0 traffic -> low | KILLED | hist+props | stream_registry_recount, bucket_edges |
| X06_density_mid_edge | 4 traffic -> high | KILLED | hist+props | stream_registry_recount, bucket_edges |
| X07_speed_fast_edge | 18.0 edge | KILLED | hist+props | stream_registry_recount, bucket_edges |
| X08_bucket_uses_speed1 | wrong ego speed in bucket | KILLED | hist+props | stream_registry_recount, bucket_edges |
| X09_validate_nan_unchecked | NaN passes bounds? (nan<lo False) | KILLED | props | hash_rejects_nan, validate_bounds_exact_and_outside |
| X10_validate_bool_unchecked | bool as number | KILLED | props | validate_junk_never_passes |
| X11_actors_len_lt1 | 2 actors accepted | KILLED | props | validate_enums |
| X12_scope_inverted | family scoping inverted | KILLED | hist+props | draw_valid, roundtrip_lossless, validate_bounds_exact_and_outside, validate_max_traffic, validate_coupled_rules, validate_enums |
| X13_rl_d1_unchecked | rule dropped | KILLED | props | validate_coupled_rules |
| X14_stalled_d1_unchecked | rule dropped | KILLED | props | validate_coupled_rules |
| X15_brake_edge | > -> >= on 4.0 m/s brake | KILLED | hist+props | draw_valid, roundtrip_lossless, validate_coupled_rules, wiring_run_clips |
| X16_side_zero_allowed | side 0 accepted | KILLED | props | validate_enums, validate_junk_never_passes |
| X17_spawn_seed_above_max | draw beyond bound | KILLED | hist+props | draw_valid, roundtrip_lossless, validate_max_traffic, wiring_run_clips |
| X18_cutin_relspeed_floor_removed | redundant clamp? | SURVIVED | - |  |
| X19_rl_trigger_unclamped | clamp dropped | KILLED | hist+props | draw_valid, roundtrip_lossless, validate_max_traffic, wiring_run_clips |
| X20_rl_span_unclamped | clamp redundant? | SURVIVED | - |  |
| X21_route_t_always_zero | turn routes at t=0 | KILLED | hist+props | ego_speed, distribution |
| X22_weather_uniform | weights ignored | KILLED | hist+props | distribution |
| X23_deck_inverted | spawn kinds on wrong map | KILLED | props | draw_valid |
| X24_load_skips_coverage_sum | coverage/accepted check dropped | KILLED | props | registry_load_fuzz, registry_load_structure_fuzz |
| X25_save_not_atomic | direct write | KILLED | props | registry_atomic_save |
| X26_linear_not_smoothstep | lane change profile | KILLED | props | actor_track_shape |
| X27_zero_duration_div | dur=0 divides | KILLED | hist+props | actor_track_bounds, actor_track_monotone_continuous, actor_track_endpoints |
| X28_ramp_distance_wrong | distance not the integral | KILLED | props | actor_track_shape |
| X29_cross_same_side | runner never crosses | KILLED | hist+props | actor_track_endpoints, actor_track_shape |
| X30_next_63_attempts | off by one | KILLED | props | next_oracle |
| X31_speed_dist_t_le_t0 | equivalent at t==t0? | SURVIVED | - |  |
| X32_ctor_min_traffic_1 | max_traffic 0 rejected | KILLED | props | constructor_rejects_bad |
| X33_ctor_min_lt_max | equal range rejected | KILLED | props | determinism, draw_valid, draw_no_float_noise, roundtrip_lossless, hash_every_leaf, hash_rejects_nan |
| X34_get_index_off_by_one | IndexError | KILLED | props | validate_enums |
| X35_json_ensure_ascii_off | non-ASCII map breaks hash encode | KILLED | props | determinism, roundtrip_lossless, hash_every_leaf, stream_registry_recount, registry_roundtrip, registry_atomic_save |
| X36_hash_15_hex | hash length | KILLED | props | hash_every_leaf |
| X37_universe_no_weather | bucket total wrong | KILLED | hist+props | bucket_universe_contains_draws |
| X38_fraction_counts_not_buckets | fraction > 1 | KILLED | hist+props | stream_registry_recount |
| X39_coverage_one_family | per-family lost | KILLED | hist+props | stream_registry_recount |
| X40_ego_speed_jump_8 | ego profile too wild | KILLED | props | ego_speed |
| X41_cutin_v1_floor_removed | floor 2.0 dropped | KILLED | hist+props | draw_valid, roundtrip_lossless, validate_bounds_exact_and_outside, validate_enums |
| X42_normal_v0_cap_removed | 30 m/s cap dropped | KILLED | hist+props | draw_valid, validate_max_traffic |
| X43_tod_to_24 | tod above 23.75 | KILLED | hist+props | roundtrip_lossless, wiring_run_clips |
| X44_rl_spawn_highway | runner on a highway | KILLED | hist+props | draw_valid |
| X45_seed_concat_ambiguity | (1,11) == (11,1) | KILLED | hist+props | key_injective_small_grid |
| X46_provenance_seed_zero | provenance wrong | KILLED | hist+props | roundtrip_lossless, wiring_run_clips |
| X47_dup_hash_registered_twice | extra hash per add | KILLED | hist+props | stream_registry_recount, registry_roundtrip, registry_atomic_save, wiring_run_clips |
| X48_actor_speed_swapped | speeds swapped | KILLED | props | actor_track_endpoints, actor_track_shape |
| X49_trigger_ignored_in_track | lateral move ignores trigger | KILLED | hist+props | actor_track_endpoints, actor_track_shape |
| X50_ego_speed_max_min | clamp swapped | KILLED | hist+props | ego_speed, wiring_clip_plan |
| Y01_plan_duration_plus1 | plan length wrong | KILLED | hist+props | wiring_clip_plan |
| Y02_plan_tags_drop_family | tag lost | KILLED | hist+props | wiring_clip_plan |
| Y03_write_scenario_overwrites | x-mode lost | KILLED | props | wiring_write_scenario_x_mode |
| Y04_coverage_rejected_is_accepted | wrong counter in coverage file | KILLED | props | wiring_run_clips |
| Y05_long_clips_gt1_allowed | 1 long clip allowed | KILLED | props | wiring_rejects_long_clips |
| Y06_plan_seed_session_seed | plan.seed = run seed (== gen seed via CLI) | SURVIVED | - |  |
| Y07_write_scenario_seed_zero | provenance seed wrong | KILLED | hist+props | wiring_run_clips |
| Y08_registry_saved_only_end | no cross-session dedupe (== Historian D10) | KILLED | hist+props | wiring_run_clips |
| Y09_coverage_file_not_written | coverage file absent | KILLED | hist+props | wiring_run_clips |
| Y10_traffic_ahead_d0 | wrong field | KILLED | hist+props | wiring_clip_plan |
| Y11_plan_tod_dropped | time of day ignored | KILLED | props | wiring_clip_plan |
| Y12_plan_weather_clear | weather ignored | KILLED | hist+props | wiring_clip_plan |
