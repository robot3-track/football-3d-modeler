import argparse
import os
import sys

try:
    from inference_sdk import InferenceHTTPClient
    from inference_sdk.webrtc import WebcamSource, StreamConfig, VideoMetadata
except ImportError as exc:
    print("Missing dependency: inference-sdk. Install it with `pip install -U inference-sdk`.")
    raise SystemExit(1) from exc


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a Roboflow serverless video streaming session via WebRTC."
    )
    parser.add_argument(
        "--api-key",
        help="Roboflow API key. If omitted, will read ROBOFLOW_API_KEY from environment.",
    )
    parser.add_argument(
        "--api-url",
        default="https://serverless.roboflow.com",
        help="Roboflow serverless API base URL.",
    )
    parser.add_argument(
        "--workflow",
        default="soccer-vsoccer-3ezqd-qdvg3-1-yolo11n-t1-logic",
        help="Roboflow workflow name.",
    )
    parser.add_argument(
        "--workspace",
        default="yolo-soccer-data",
        help="Roboflow workspace name.",
    )
    parser.add_argument(
        "--image-input",
        default="image",
        help="The image input field name for the workflow.",
    )
    parser.add_argument(
        "--plan",
        default="webrtc-gpu-medium",
        help="Requested plan for the streaming session.",
    )
    parser.add_argument(
        "--region",
        default="us",
        help="Requested region for the streaming session.",
    )
    parser.add_argument(
        "--resolution",
        default="1280x720",
        help="Webcam resolution in WIDTHxHEIGHT format.",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=0,
        help="Webcam device index, when using webcam source.",
    )
    return parser.parse_args()


def parse_resolution(value: str):
    try:
        width, height = value.split("x")
        return int(width), int(height)
    except Exception:
        raise argparse.ArgumentTypeError(
            "Resolution must be in WIDTHxHEIGHT form, e.g. 1280x720"
        )


def main():
    args = parse_args()
    api_key = args.api_key or os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        print("Error: ROBOFLOW_API_KEY must be provided via --api-key or environment variable.")
        sys.exit(1)

    width, height = parse_resolution(args.resolution)

    client = InferenceHTTPClient.init(api_url=args.api_url, api_key=api_key)

    source = WebcamSource(resolution=(width, height), device_index=args.device_index)

    config = StreamConfig(
        processing_timeout=3600,
        requested_plan=args.plan,
        requested_region=args.region,
    )

    session = client.webrtc.stream(
        source=source,
        workflow=args.workflow,
        workspace=args.workspace,
        image_input=args.image_input,
        config=config,
    )

    @session.on_frame
    def show_frame(frame, metadata):
        import cv2

        cv2.imshow("Workflow Output", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            session.close()

    @session.on_data()
    def on_data(data: dict, metadata: VideoMetadata):
        print(f"Frame {metadata.frame_id}: {data}")

    print("Starting Roboflow WebRTC stream. Press 'q' in the display window to stop.")
    session.run()


if __name__ == "__main__":
    main()
