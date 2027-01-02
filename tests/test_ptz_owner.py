"""One camera, one owner: who may move it, and how it changes hands."""

from __future__ import annotations

import random
import threading
import time

import numpy as np
import pytest

from core import ptz_core, ptz_owner
from core.ptz_aim_core import AimController
from core.ptz_owner import LeaseRefused, LeaseRevoked, Owner, acting_as
from core.ptz_tracking_core import AutoPtzController, PtzCommand
from web.services import ptz_aim_service

CAMERA = 0


class RecordingClient:
    """Stands in for the ONVIF connection; knows whether the motor runs."""

    def __init__(self) -> None:
        self.log: list[str] = []
        self.running = threading.Lock()
        self.overlaps = 0
        self.move_seconds = 0.0

    def continuous_move(self, **_kwargs) -> None:
        if not self.running.acquire(blocking=False):
            self.overlaps += 1
            return
        self.log.append("start")
        time.sleep(self.move_seconds)
        self.log.append("stop")
        self.running.release()

    def goto_preset(self, **_kwargs) -> None:
        self.log.append("goto")

    def stop(self, **_kwargs) -> None:
        self.log.append("user stop")


@pytest.fixture
def client(monkeypatch):
    ptz_owner.reset_for_tests()
    client = RecordingClient()
    monkeypatch.setattr(ptz_core, "_get_cached_client", lambda _camera_id: client)
    yield client
    ptz_owner.reset_for_tests()


def move() -> None:
    ptz_core.continuous_move(CAMERA, pan=1.0, duration_ms=50)


# Who takes the camera from whom: (holder, newcomer) -> newcomer gets it.
LEASE_PAIRS = {
    (Owner.PATROL, Owner.PATROL): False,
    (Owner.PATROL, Owner.USER): True,
    (Owner.PATROL, Owner.SETUP): True,
    (Owner.USER, Owner.PATROL): False,
    (Owner.USER, Owner.USER): True,
    (Owner.USER, Owner.SETUP): True,
    (Owner.SETUP, Owner.PATROL): False,
    (Owner.SETUP, Owner.USER): False,
    (Owner.SETUP, Owner.SETUP): False,
}
COMMAND_PAIRS = {
    (Owner.PATROL, Owner.FOLLOW): True,
    (Owner.PATROL, Owner.USER): True,
    (Owner.USER, Owner.FOLLOW): False,
    (Owner.USER, Owner.USER): True,
    (Owner.SETUP, Owner.FOLLOW): False,
    (Owner.SETUP, Owner.USER): False,
}


@pytest.mark.parametrize(("pair", "allowed"), LEASE_PAIRS.items())
def test_job_against_job(client, pair, allowed):
    told = []
    holder = ptz_owner.acquire(CAMERA, pair[0], "Old", on_revoke=lambda: told.append(1))
    if not allowed:
        with pytest.raises(LeaseRefused, match="Old is using the camera"):
            ptz_owner.acquire(CAMERA, pair[1], "New")
        assert not holder.revoked and not told
        return
    new = ptz_owner.acquire(CAMERA, pair[1], "New")
    assert holder.revoked and told == [1]
    assert ptz_owner.holder(CAMERA) is new
    holder.release()
    assert ptz_owner.holder(CAMERA) is new, "a late release must not free the new job"


@pytest.mark.parametrize(("pair", "allowed"), COMMAND_PAIRS.items())
def test_single_command_against_job(client, pair, allowed):
    holder = ptz_owner.acquire(CAMERA, pair[0], "Old")
    with acting_as(pair[1]):
        if allowed:
            move()
        else:
            with pytest.raises(LeaseRefused):
                move()
    assert client.log == (["start", "stop"] if allowed else [])
    assert holder.revoked is allowed


def test_revoked_job_cannot_start_again(client):
    lease = ptz_owner.acquire(CAMERA, Owner.USER, "Drive")
    with lease.acting():
        move()
    ptz_core.stop(CAMERA)
    client.log.clear()
    with lease.acting(), pytest.raises(LeaseRevoked):
        move()
    with pytest.raises(LeaseRevoked):
        lease.begin_motion()
    assert client.log == []


def test_user_move_waits_until_the_old_job_has_stopped_its_motor(client):
    lease = ptz_owner.acquire(CAMERA, Owner.USER, "Drive")
    lease.begin_motion()
    client.log.append("job start")
    user = threading.Thread(target=move)
    user.start()
    assert lease.wait(2.0), "the job hears at once that it lost the camera"
    time.sleep(0.05)
    assert client.log == ["job start"]
    client.log.append("job stop")
    lease.end_motion()
    user.join(2.0)
    assert client.log == ["job start", "job stop", "start", "stop"]


def test_lost_stop_does_not_lock_the_user_out(client, monkeypatch):
    monkeypatch.setattr(ptz_owner, "HANDOVER_TIMEOUT_SEC", 0.05)
    lease = ptz_owner.acquire(CAMERA, Owner.USER, "Drive")
    lease.begin_motion()  # and its stop never gets through
    with pytest.raises(LeaseRefused, match="not confirmed"):
        move()
    ptz_core.stop(CAMERA)
    move()
    assert client.log == ["user stop", "start", "stop"]


def test_stop_ends_every_job_but_setup(client):
    for owner in (Owner.PATROL, Owner.USER):
        lease = ptz_owner.acquire(CAMERA, owner, "Job")
        ptz_core.stop(CAMERA)
        assert lease.revoked
    setup = ptz_owner.acquire(CAMERA, Owner.SETUP, "Setup")
    ptz_core.stop(CAMERA)
    assert not setup.revoked
    assert client.log == ["user stop"] * 3, "the motor is stopped in any case"


def test_followings_stop_does_not_disturb_a_users_drive(client):
    lease = ptz_owner.acquire(CAMERA, Owner.USER, "Drive")
    with acting_as(Owner.FOLLOW):
        ptz_core.stop(CAMERA)
    assert client.log == [] and not lease.revoked


def test_following_skips_quietly_and_a_click_on_overview_wins(client):
    controller = AutoPtzController(
        camera_provider=lambda: {"id": CAMERA, "ptz": {"overview_preset": "1"}},
        worker_enabled=False,
    )
    lease = ptz_owner.acquire(CAMERA, Owner.USER, "Drive")
    controller._run_with_retry(PtzCommand("goto", CAMERA, preset_token="1"))
    assert client.log == [] and not lease.revoked
    controller.return_to_overview(by_user=True)
    assert client.log == ["goto"] and lease.revoked


class Pause:
    def __init__(self) -> None:
        self.reason = ""

    def pause_for_external(self, reason: str) -> bool:
        if self.reason and self.reason != reason:
            raise RuntimeError(f"paused by {self.reason}")
        self.reason = reason
        return True

    def resume_from_external(self) -> bool:
        self.reason = ""
        return True


def wait_for(condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_stop_button_ends_click_to_aim(client):
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 255, (240, 320, 3), np.uint8)
    pause = Pause()
    aim: AimController = ptz_aim_service.create_controller(
        lambda: np.roll(frame, rng.integers(-3, 3), axis=1), external_pause=pause
    )
    client.move_seconds = 0.05
    aim.start(CAMERA, 0.9, 0.9)
    wait_for(lambda: "start" in client.log)
    ptz_core.stop(CAMERA)
    assert pause.reason == "", "the new owner can pause following at once"
    wait_for(lambda: not aim.status()["active"])
    assert aim.status()["state"] == "cancelled"
    moves = client.log.count("start")
    time.sleep(0.1)
    assert client.log.count("start") == moves


def test_other_cameras_are_independent(client):
    ptz_owner.acquire(1, Owner.SETUP, "Setup")
    move()
    assert client.log == ["start", "stop"]


def test_reading_focus_does_not_take_the_camera(client):
    client.get_focus_capabilities = lambda: {"supported": True}
    lease = ptz_owner.acquire(CAMERA, Owner.USER, "Drive")
    assert ptz_core.get_focus_capabilities(CAMERA) == {"supported": True}
    assert not lease.revoked


def test_two_owners_never_drive_at_once(client, monkeypatch):
    """Random jobs, moves and stops from many threads for a while."""
    motor = threading.Lock()
    faults: list[str] = []
    done = threading.Event()

    def drive(seconds: float) -> None:
        if not motor.acquire(blocking=False):
            faults.append("two owners drive")
            return
        time.sleep(seconds)
        motor.release()

    client.continuous_move = lambda **_kw: drive(0.001)

    def job(owner: Owner, seed: int) -> None:
        rng = random.Random(seed)
        while not done.is_set():
            try:
                lease = ptz_owner.acquire(CAMERA, owner, owner.name)
            except (LeaseRefused, LeaseRevoked):
                time.sleep(0.001)
                continue
            try:
                for _ in range(rng.randint(1, 5)):
                    lease.begin_motion()
                    try:
                        drive(rng.random() * 0.002)
                    finally:
                        lease.end_motion()
                    lease.wait(rng.random() * 0.002)
            except LeaseRevoked:
                pass
            finally:
                lease.release()

    def commands(owner: Owner, seed: int) -> None:
        rng = random.Random(seed)
        with acting_as(owner):
            while not done.is_set():
                try:
                    move()
                except LeaseRefused:
                    pass
                time.sleep(rng.random() * 0.004)

    def stops() -> None:
        while not done.is_set():
            ptz_owner.prepare_stop(CAMERA)
            time.sleep(0.003)

    workers = [
        threading.Thread(target=job, args=(owner, seed))
        for seed, owner in enumerate(
            (Owner.PATROL, Owner.USER, Owner.USER, Owner.SETUP)
        )
    ]
    workers += [
        threading.Thread(target=commands, args=(owner, seed))
        for seed, owner in enumerate((Owner.FOLLOW, Owner.USER, Owner.USER))
    ]
    workers.append(threading.Thread(target=stops))
    for worker in workers:
        worker.start()
    time.sleep(3.0)
    done.set()
    for worker in workers:
        worker.join(15.0)
        assert not worker.is_alive(), "a waiting owner was forgotten"
    assert faults == []
    assert ptz_owner.holder(CAMERA) is None


def test_arrows_are_refused_while_a_guided_test_step_moves(client, monkeypatch):
    from core import ptz_empirical_probe as probe

    step = {"id": "pan", "kind": "continuous", "inputs": {"pan": 1.0}}
    session = probe.ProbeSession(
        camera_id=CAMERA, camera_ip="", cases=[step], current_index=0, started_at=0.0
    )
    monkeypatch.setattr(probe, "get_session", lambda _camera_id: session)
    monkeypatch.setattr(probe, "_persist_session", lambda _session: None)
    client.move_seconds = 0.3
    worker = threading.Thread(target=probe.execute_step, args=(CAMERA, "pan"))
    worker.start()
    wait_for(lambda: client.log)
    with pytest.raises(LeaseRefused, match="guided camera test"):
        move()
    worker.join(2.0)
    move()
    assert client.log == ["start", "stop"] * 2 and client.overlaps == 0
