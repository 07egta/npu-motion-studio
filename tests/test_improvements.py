import time
from pathlib import Path

from test_app import make_client

from npu_motion_studio.engines.openvino_lcm import FLUX_MODEL_FILES, _is_flux, _missing_files


def test_cancel_history_and_demo_uses_images(tmp_path: Path) -> None:
    image = "data:image/png;base64,iVBORw0KGgo="
    body = {
        "creation_mode": "transition",
        "input_image_data_url": image,
        "target_image_data_url": image,
    }
    with make_client(tmp_path) as client:
        first = client.post("/api/jobs", json=body).json()
        second = client.post("/api/jobs", json=body).json()
        assert client.delete(f"/api/jobs/{second['id']}").json()["state"] == "cancelled"
        for _ in range(100):
            job = client.get(f"/api/jobs/{first['id']}").json()
            if job["state"] == "completed":
                break
            time.sleep(0.05)
        items = client.get("/api/history").json()
        assert len(items) == 1
        assert image in client.get(items[0]["url"]).text
        assert client.get("/api/history/..%2Fsecret.svg").status_code == 404
        assert client.get(f"/api/jobs/{second['id']}").json()["state"] == "cancelled"


def test_flux_model_detection(tmp_path: Path) -> None:
    (tmp_path / "model_index.json").write_text('{"_class_name": "Flux2KleinPipeline"}')
    assert _is_flux(tmp_path)
    assert len(_missing_files(tmp_path)) == len(FLUX_MODEL_FILES) - 1


def test_video_frames_and_size_follow_model_limits() -> None:
    from npu_motion_studio.engines.ltx_video import frame_count, frame_size

    assert frame_count(2.0) == 49
    assert frame_count(10.0) == 121
    assert frame_size("fun", (1920, 1080)) == (704, 480)
    assert frame_size("fun", (900, 1600)) == (480, 704)
    assert frame_size("fast", (512, 512)) == (512, 512)
