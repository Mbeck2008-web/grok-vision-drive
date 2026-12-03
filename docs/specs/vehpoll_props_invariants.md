# veh-poll invariants (Breaker / GVD swarm-4), written BEFORE the attack tests

Target: `with_brake_lights(cars, bng[, stats])` and helpers in `python/collect/recorder_v4.py`
on gvd/recorder-veh-poll (PR #305). Reference: main 6bbddf0. Tracer's own tests are not reused;
the fake wire here is a replica of beamngpy 1.36 `Connection.recv` / `Response.recv`
(wheel beamngpy-1.36, connection.py: parks every non-requested id in `received_messages`,
returns only the requested id, blocks on `skt.recv()` otherwise).
Gate G = `beamngpy.__version__` is a str that, stripped, fullmatches `1\.36(\.\d+)?`.

## Output / contract
- **O1 totality**: `with_brake_lights` never raises an `Exception`, for any `cars` (None, [], junk rows,
  dup/None/non-str names) and any bng (raising everywhere, partial, spy), any version string.
- **O2 shape**: output length == number of dict rows, order kept, each row == `{**car, name:str, brake_lights}`;
  input rows never mutated; `[]` for no dict rows.
- **O3 main-equivalence (fallback, G false)**: output is byte-identical (json, sorted keys) to main 6bbddf0 for
  the same cars + same fake sim, for non-empty rows. For empty rows output is `[]` (== main).
- **O4 main-equivalence (G true, healthy or fully-stalled sim)**: same output as main.
- **O5 never the ego lamp**: a traffic row never gets the player's lamp when the player lookup succeeded.

## Calls on bng
- **C1 empty skip**: no dict rows -> zero bng / vehicles / handle / connection calls or attribute reads.
- **C2 fallback privacy (G false)**: no read or write of any single-underscore attribute or
  `received_messages` on bng, vehicles, handles, or connections, and a pre-seeded `_ABANDONED`
  entry is untouched; the public call sequence on bng equals main's for non-empty rows.
- **C3 version fuzz**: for every version value, "pipelined" (a `_send` ahead) happens iff G.

## Wire hygiene / liveness (G true)
- **W1 no wait on abandoned**: if `get_current` raised, the recorder never calls `recv` for the
  sent-ahead id (no blocking, no socket read added by the abandon path).
- **W2 no leak, no premature forget** (exact): after the sim drains (release all, one other-recv that
  reads the wire, then an empty-rows call), `_ABANDONED` == the ahead ids whose reply was lost and not yet
  delivered; `received_messages` holds no recorder-sent id.
- **W3 sweep before the `[]` shortcut**: an empty-rows call pops a parked abandoned reply.
- **W4 cap**: `len(_ABANDONED) <= 64` after every call and at every ahead send (`< 64` before the send);
  parked-ours + abandoned never exceeds 64. n in {63,64,65,200,10000} lost replies.
- **W5 serial at cap**: at 64 outstanding, with a healthy sim, zero ahead sends, exactly one serial
  `get_player_vehicle_id` per non-empty call, and output == main's. Pipelining resumes once replies arrive and drain.
- **W6 no extra wait vs main**: recorder's blocking recvs per call <= main's blocking recvs per call under the
  same sim script. (Real-thread watchdog 5 s for never / late / past-bound.)

## Counter (97eac6a+, `stats["lamps_skipped"]`)
- **K1** never negative; **K2** monotone non-decreasing; **K3** `skipped + done == calls`, where
  skipped = calls with no dict rows and done = calls that reached the lookup; **K4** `stats=None`
  or a non-dict never raises and counts nothing; **K5** other keys of `stats` untouched.

## Known-weak spots to attack (expected findings, not claims)
- F1 lost replies hold slots forever (pipeline never resumes after 64 lost).
- F2 `pending.recv` failing after `get_current` succeeded -> falls to serial `ask()` (2 waits vs main's 1) and the first reply is not abandoned.
- F3 gate regex `\d` accepts non-ASCII digits.
