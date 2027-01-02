"""The settings go into the debug log; no login may go with them."""

import json
import time

import pytest

import config
from utils.log_safety import config_for_log, hide_camera_address

LOGIN = "hunter2-login"


@pytest.mark.parametrize(
    "key",
    [
        "EDIT_PASSWORD",
        "MQTT_PASS",
        "FTP_PWD",
        "SECRET_KEY",
        "TELEGRAM_BOT_TOKEN",
        "CLOUD_CREDENTIALS",
        "CAMERA_LOGIN",
        "MQTT_USERNAME",
        "HTTP_AUTH",
        "TELEGRAM_CHAT_ID",
        "TELEGRAM_CHATID",
        "WEATHER_API_KEY",
        "password",
    ],
)
def test_login_settings_are_hidden_by_their_name(key: str) -> None:
    assert config_for_log({key: LOGIN}) == {key: "***"}
    assert config_for_log({key: 123456}) == {key: "***"}
    assert config_for_log({key: [LOGIN]}) == {key: "***"}


@pytest.mark.parametrize(
    "key",
    [
        "LOCATION_DATA",
        "DAY_AND_NIGHT_CAPTURE_LOCATION",
        "latitude",
        "STATION_LONGITUDE",
        "MAP_COORDINATES",
        "lat",
        "STATION_LON",
        "lng",
        "STATION_GPS",
    ],
)
def test_the_place_of_the_station_is_hidden(key: str) -> None:
    assert config_for_log({key: 52.516}) == {key: "***"}
    assert config_for_log({key: {"a": 52.516}}) == {key: "***"}


def test_logins_deeper_in_the_settings_are_hidden() -> None:
    cameras = [
        {"name": "Garden", "password": LOGIN},
        {"streams": ({"url": f"http://192.0.2.1/{LOGIN}/video"},)},
        f"rtsp://192.0.2.1/{LOGIN}/stream",
    ]
    text = json.dumps(
        config_for_log({"CAMERAS": cameras, "MORE": {"A": {"PWD": LOGIN}}})
    )

    assert LOGIN not in text
    assert "Garden" in text


@pytest.mark.parametrize(
    "key", ["VIDEO_SOURCE", "CAMERA_URL", "SNAPSHOT_URI", "STREAM"]
)
@pytest.mark.parametrize("scheme", ["rtsp", "http", "https"])
def test_login_in_the_path_of_a_camera_address_is_hidden(key: str, scheme: str) -> None:
    address = f"{scheme}://192.0.2.1/{LOGIN}/11"
    assert config_for_log({key: address}) == {key: f"{scheme}://[hidden]"}


@pytest.mark.parametrize("scheme", ["rtsp", "rtsps", "rtspt", "rtmp", "rtmps", "onvif"])
def test_camera_address_in_a_message_is_hidden(scheme: str) -> None:
    text = hide_camera_address(f"open {scheme}://192.0.2.1/{LOGIN}/11 failed")
    assert text == f"open {scheme}://[hidden] failed"


@pytest.mark.parametrize(
    "address",
    [
        f"viewer:{LOGIN}@192.0.2.1:554/11",
        f"viewer:{LOGIN}@camera.example",
        f"viewer:a@b/{LOGIN}@192.0.2.1",
    ],
)
def test_login_without_a_scheme_is_hidden(address: str) -> None:
    assert hide_camera_address(f"open {address} failed") == "open [hidden] failed"
    assert LOGIN not in str(config_for_log({"NOTE": address}))


@pytest.mark.parametrize(
    "part", ["a:", "x", "a.", "-", "@", "a:b@", "-@", "/-", "k=v:1,", "a://", "-:/"]
)
@pytest.mark.parametrize("end", ["", "@", "@h", ":p@h"])
def test_long_text_without_spaces_takes_no_time(part: str, end: str) -> None:
    """The time must grow with the length, not with its square."""
    text = part * (200_000 // len(part)) + end
    begin = time.process_time()
    hide_camera_address(text)
    assert time.process_time() - begin < 2


def test_every_default_setting_can_be_logged_and_most_stay_readable() -> None:
    settings = {**config.DEFAULTS, "MQTT_PORT": 1883, "MQTT_USERNAME": ""}
    logged = config_for_log(settings)

    json.dumps(logged)
    assert logged["MQTT_PORT"] == 1883
    assert logged["MQTT_USERNAME"] == ""
    assert logged["EXIF_GPS_ENABLED"] == config.DEFAULTS["EXIF_GPS_ENABLED"]
    assert logged["STREAM_SOURCE_MODE"] == "auto"
    assert str(config.DEFAULTS["LOCATION_DATA"]["latitude"]) not in str(logged)
    hidden = [key for key, value in logged.items() if value == "***"]
    assert len(hidden) < 8, hidden


def test_ordinary_text_stays_readable() -> None:
    for text in (
        "https://huggingface.co/some/model: 404",
        "12:30:05 ratio 16:9, write to someone@example.org",
        "rtsp://127.0.0.1:8554/camera",
        "rtsp://localhost/camera",
    ):
        assert hide_camera_address(text) == text
