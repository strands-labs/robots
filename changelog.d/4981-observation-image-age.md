### Added: an observation says how old each camera frame was, and a run reports the distribution

`Observation.t` is when a read began, but a camera frame can have been captured up to `max_age_s` (1 s) earlier, and
nothing said so: `Cameras.stamps` and `Cameras.ages()` held the capture times, and `Robot.observe` dropped them. A frame
that was 900 ms old looked the same as a fresh one, and a camera that stopped delivering was left out without a trace.

`Cameras.read` now fixes each camera's frame age at the start of the read (`Cameras.image_ages()`, `None` for a camera
it left out), and `Robot.observe(images=True)` puts it on the new `Observation.image_age_s`. A driver reports ages with
an optional `image_ages()` verb (`HasCameras` adds it to a driver that has `cameras`; the Feetech driver and a remote
body over the mesh have it); a body without it, and any read with `images=False`, leaves the field `None`. The field is
left out of `==`, since it differs on every read, and `json_safe` and the mesh observe payload carry it. `RunResult`
gains `obs_age_p50_s`, `obs_age_p99_s`, `late_frames`, `dropped_frames` and `image_ticks`, filled from the ticks that
read images in fixed memory (1 ms bins up to 5 s). The age is taken at the read, not at the write, and counted from when the host received the frame, so the camera's own
buffering, USB and decode time are not in it. A mesh peer's `image_age_s` is checked on arrival (a dict of camera names
to finite ages of 0 or more, or `null`) and dropped if it is not, and `AgeStats` never raises on what it is given.

`types.joints._eq` now skips a field declared `compare=False`, as `dataclasses` does. `start_pose` moved from
`robot/run/loop.py` to `robot/run/start_pose.py` to keep `loop.py` under the 250-line limit.
