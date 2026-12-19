import argparse

from framer.capture import capture


def run() -> None:
    parser = argparse.ArgumentParser(description="Захват видео с веб-камеры")
    parser.add_argument(
        "--camera", type=int, default=0, help="номер камеры (по умолчанию 0)"
    )
    parser.add_argument("--debug", action="store_true", help="показать видео")
    parser.add_argument(
        "--execute", action="store_true", help="выполнять команды FOMT в ОС"
    )
    args = parser.parse_args()
    if args.camera < 0:
        parser.error("Номер камеры должен быть неотрицательным")

    try:
        capture(args.camera, args.debug, execute=args.execute)
    except OSError as error:
        raise SystemExit(str(error)) from error
