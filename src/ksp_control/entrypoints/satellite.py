"""Put a satellite on the orbit of a positioning contract.

Flies the accepted satellite contract around Kerbin, or accepts the best
offered one when none is pending: waits for the launch window (the moment
the launch site passes under the target plane), launches the craft as
"Sonda <invented name>", climbs to a circular parking orbit, corrects the
plane at the right node and plans the two burns that give the orbit its
apoapsis and periapsis. A burn due within the alarm threshold (an hour by
default) is executed at once with time warp; a later one is left as a
maneuver node with a game alarm (it pauses the game and rings), and the
script waits while you play: when the alarm time comes it executes the
burn itself, once the probe is the active vessel (from the space center
or the tracking station it switches to it; while you fly another vessel it
warns and waits). With --no-wait it stops instead and leaves the burns to
you.

The orbit is read from the contract text; nothing is read from or written
to the save files. On orbits so eccentric (above 0.05) that the game
checks where the periapsis lies, the apoapsis burn waits for the point
where the periapsis must be, as the contract text gives it; contracts
whose text does not say are left aside.

While it waits for the launch window, a countdown runs on the game screen
and in the terminal (time warp slows down as the moment nears).

Run again for a contract already accepted whose probe is in orbit (after
closing the game while it waited, or after flying a burn by hand), it
carries on with that probe from its orbit instead of launching another:
it plans what is left (plane change, apoapsis, periapsis) and trims the
apsides to within 1% of the contract's.

Ctrl+C asks it to stop at the next safe point: before the lift-off (the
countdown included) it calls the launch off, leaving the vessel on the
pad; afterwards (also while waiting for an alarm) it finishes the climb
or the burn under way and leaves the remaining burns as nodes with
alarms. A second Ctrl+C stops it
at once, leaving the vessel to you.

Examples:
    See which contract it would fly, the launch window and the delta-v of
    the burns, without launching::

        ksp-satellite --craft "Sonda v1" --dry-run

    Fly it::

        ksp-satellite --craft "Sonda v1"
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ksp_control.adapters.game.krpc_connection import KrpcEndpoint
from ksp_control.adapters.countdown_line import CountdownLine
from ksp_control.adapters.game.krpc_satellite import KrpcSatelliteGame
from ksp_control.adapters.interrupt import TwoStepInterrupt
from ksp_control.adapters.names import person_names
from ksp_control.adapters.persistence.json_flight_turn import JsonFlightTurn
from ksp_control.adapters.persistence.json_satellite_missions import JsonSatelliteMissions
from ksp_control.adapters.persistence.json_vessel_designs import JsonVesselDesigns
from ksp_control.application.flight_turn import FlightTurn
from ksp_control.application.ports import GameUnavailableError
from ksp_control.application.satellite_flight import SatelliteFlightDirector, SatelliteFlightError
from ksp_control.application.satellite_mission import (
    MissionError,
    MissionOptions,
    MissionPreview,
    MissionResult,
    SatelliteMission,
)
from ksp_control.domain.constellation import format_duration
from ksp_control.domain.tourism import ContractStatus
from ksp_control.domain.tourism import FlightProfile

logger = logging.getLogger("ksp_control.satellite")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments without the program name; ``None`` uses ``sys.argv``.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(
        description="Fly a satellite positioning contract: launch window, parking orbit, plane "
                    "change and the burns to the contract's orbit."
    )
    parser.add_argument("--craft", required=True,
                        help="Name of the VAB craft to launch, e.g. \"Sonda v1\".")
    parser.add_argument("--vessel-prefix", default="Sonda",
                        help="The vessel is named this plus an invented person's name, e.g. "
                             "\"Sonda John Doe\" (default: Sonda).")
    parser.add_argument("--designs", default="data/vessel-designs.json",
                        help="File where the craft of each renamed vessel is recorded, so the "
                             "economy monitor adds up the flights of one design.")
    parser.add_argument("--missions", default="data/satellite-missions.json",
                        help="File where the probe launched for each contract is recorded, so "
                             "a later run resumes exactly that probe.")
    parser.add_argument("--flight-lock", default="data/flight-lock.json",
                        help="File shared by ksp-tourism, ksp-satellite and ksp-constellation to "
                             "take turns at the game: one flies while the others wait, and a "
                             "script waiting for an alarm leaves the game to the others "
                             "(default: data/flight-lock.json).")
    parser.add_argument("--orbit", type=float, default=80_000.0,
                        help="Altitude of the circular parking orbit in metres; must be above "
                             "70,000 (default: 80,000).")
    parser.add_argument("--no-launch-window", action="store_true",
                        help="Launch east at once instead of waiting for the target plane; the "
                             "whole plane change is then done in the parking orbit (costly).")
    parser.add_argument("--alarm-threshold", type=float, default=60.0,
                        help="Minutes of game time: a burn due sooner is executed at once with "
                             "time warp, a later one is left as a node with an alarm "
                             "(default: 60).")
    parser.add_argument("--alarm-lead", type=float, default=5.0,
                        help="Minutes between an alarm and the start of its burn (default: 5).")
    parser.add_argument("--alarm-margin", type=float, default=60.0,
                        help="Minutes of game time after the launch that must be free of game "
                             "alarms for the mission to start (default: 60, 0: ignore alarms).")
    parser.add_argument("--no-wait", action="store_true",
                        help="Stop once a far burn is left as a node with an alarm, instead of "
                             "waiting for the alarm and executing it.")
    parser.add_argument("--max-encounter-laps", type=int, default=20,
                        help="Laps of the parking orbit the transfer may be delayed to avoid "
                             "meeting the Mun (default: 20).")
    parser.add_argument("--turn-shape", type=float, default=0.6,
                        help="Shape of the gravity turn: 1 = tilt in proportion to the apoapsis "
                             "rise, lower = tilt sooner, cheaper circularization (default: 0.6; "
                             "1 cost 979 m/s of circularization on the first flight).")
    parser.add_argument("--turn-after-first-stage", action="store_true",
                        help="Start the gravity turn only once the first stage has been "
                             "dropped.")
    parser.add_argument("--max-q", type=float, default=20.0,
                        help="Throttle down while the dynamic pressure exceeds this, in kPa; "
                             "0 = never (default: 20).")
    parser.add_argument("--max-drag", type=float, default=1.0,
                        help="Throttle down while the drag exceeds this multiple of the "
                             "weight; 0 = never (default: 1).")
    parser.add_argument("--max-heat", type=float, default=80.0,
                        help="Throttle down while the hottest part is above this percentage of "
                             "the temperature it withstands; 0 = never (default: 80).")
    parser.add_argument("--min-throttle", type=float, default=0.1,
                        help="Lowest throttle the air limits may set (default: 0.1).")
    parser.add_argument("--no-warp", action="store_true",
                        help="Never use time warp (waits for the window and the burns in real "
                             "time).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only show the contract, the launch window and the burns; change "
                             "nothing.")
    parser.add_argument("--log-file", default="data/ksp-satellite.log",
                        help="Also append the log to this file, to look at a flight afterwards "
                             "(default: data/ksp-satellite.log; empty: no file).")
    parser.add_argument("--krpc-address", default="127.0.0.1", help="kRPC server address.")
    parser.add_argument("--krpc-port", type=int, default=50000,
                        help="Port of the kRPC TCP/IP server.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging.")
    args = parser.parse_args(argv)
    if args.orbit <= 70_000:
        parser.error("--orbit must be above 70,000 m, where space begins at Kerbin")
    if not 0 < args.turn_shape <= 2:
        parser.error("--turn-shape must be between 0 and 2")
    if not 0.0 <= args.min_throttle <= 1.0:
        parser.error("--min-throttle must be between 0 and 1")
    if args.alarm_threshold < 0 or args.alarm_lead < 0 or args.alarm_margin < 0:
        parser.error("alarm times cannot be negative")
    if args.max_encounter_laps < 0:
        parser.error("--max-encounter-laps cannot be negative")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the mission.

    Args:
        argv: Arguments without the program name; ``None`` uses ``sys.argv``.

    Returns:
        Process exit code: 0 when done (burns executed or left with
        alarms), 1 when the mission or the flight needs attention, 2 when
        the game cannot be reached, 130 when interrupted.
    """
    args = parse_args(argv)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file:
        Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(args.log_file, encoding="utf-8")
        # The file keeps the date too: it collects many flights.
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
        handlers.append(file_handler)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )
    # Contract titles are localized (accents).
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    game = KrpcSatelliteGame(KrpcEndpoint(args.krpc_address, args.krpc_port))
    profile = FlightProfile(
        warp=not args.no_warp,
        max_dynamic_pressure=args.max_q * 1000.0,
        max_drag_ratio=args.max_drag,
        min_throttle=args.min_throttle,
        # The RCS stays off: its thrusters push the probe off its orbit.
        use_rcs=False,
        max_heat_ratio=args.max_heat / 100.0,
        orbit_apoapsis=args.orbit,
        orbit_turn_shape=args.turn_shape,
        turn_after_first_stage=args.turn_after_first_stage,
    )
    director = SatelliteFlightDirector(game, profile, on_countdown=CountdownLine())
    options = MissionOptions(
        craft=args.craft,
        vessel_prefix=args.vessel_prefix,
        use_launch_window=not args.no_launch_window,
        alarm_threshold=args.alarm_threshold * 60.0,
        alarm_lead=args.alarm_lead * 60.0,
        alarm_margin=args.alarm_margin * 60.0 if args.alarm_margin > 0 else None,
        max_encounter_laps=args.max_encounter_laps,
        wait=not args.no_wait,
    )
    turn_port = JsonFlightTurn(Path(args.flight_lock), "ksp-satellite")
    mission = SatelliteMission(game, director, options, person_name=person_names(),
                               designs=JsonVesselDesigns(args.designs),
                               missions=JsonSatelliteMissions(args.missions),
                               turn=FlightTurn(turn_port, game))
    try:
        if args.dry_run:
            print(format_preview(mission.preview()))
            return 0

        def stop_safely() -> None:
            logger.warning("Ctrl+C: stopping at the next safe point (before the lift-off the "
                           "launch is called off; otherwise, and while waiting for an alarm, "
                           "the remaining burns are left as nodes with alarms). Press Ctrl+C "
                           "again to stop now and leave the vessel as it is.")
            mission.request_stop()

        with TwoStepInterrupt(stop_safely):
            result = mission.run()
        logger.info(format_result(result))
        return 0
    except (MissionError, SatelliteFlightError) as error:
        logger.error("Stopped: %s", error)
        return 1
    except GameUnavailableError as error:
        logger.error("Cannot talk to the game: %s", error)
        return 2
    except KeyboardInterrupt:
        logger.warning("Interrupted: if a vessel is flying, it is yours now")
        _release(game)
        return 130
    except Exception:  # noqa: BLE001 - a bug must not leave the rocket burning
        logger.exception("Unexpected error: if a vessel is flying, it is yours now "
                         "(autopilot off, throttle at zero)")
        _release(game)
        return 1
    finally:
        turn_port.close()
        game.close()


def format_preview(preview: MissionPreview) -> str:
    """Render what the mission would do.

    Args:
        preview: The preview.

    Returns:
        Several lines of text.
    """
    lines = [f"Satellite contracts: {len(preview.contracts)}"]
    for contract in preview.contracts:
        chosen = "  <- would fly" if contract is preview.contract else ""
        if contract.moves is not None and contract.status is not ContractStatus.ACTIVE:
            chosen = f"  (moves {contract.moves}: see below)"
        lines.append(f"  [{contract.status.value}, {contract.body or 'unknown body'}] "
                     f"{contract.title} - {contract.reward:,.0f} funds{chosen}")
        if contract.target is not None:
            lines.append(f"      orbit: {contract.target.describe()}")
        for objective in contract.objectives:
            lines.append(f"      - {objective.splitlines()[0]}")
    if preview.contract is None:
        lines.append("Nothing to fly.")
        return "\n".join(lines)
    if preview.probe is not None:
        lines.append(f"{preview.probe} is already in orbit for this contract: it would be "
                     "resumed from its orbit (no launch)")
        return "\n".join(lines)
    if preview.moves:
        lines.append("Offers to move a vessel:")
        lines.extend(f"  - {note}" for note in preview.moves)
    if preview.window is not None:
        window = preview.window
        lines.append(f"Launch window in {format_duration(window.ut - preview.now)} "
                     f"({'northbound' if window.ascending else 'southbound'} pass), heading "
                     f"{window.heading:.1f}°")
    else:
        lines.append("No launch window: launch east, the plane change is done in orbit")
    if preview.estimate is not None:
        estimate = preview.estimate
        lines.append(f"After the parking orbit: raise apoapsis {estimate.raise_apoapsis:,.0f} "
                     f"m/s + raise periapsis {estimate.raise_periapsis:,.0f} m/s = "
                     f"{estimate.transfer:,.0f} m/s, plus a small plane correction "
                     f"(without the launch window it would be {estimate.plane_change:,.0f} m/s)")
    if preview.alarm is not None:
        lines.append(f"Game alarm \"{preview.alarm.title}\" goes off in "
                     f"{format_duration(preview.alarm.seconds_away)}: the mission would not "
                     "start")
    return "\n".join(lines)


def format_result(result: MissionResult) -> str:
    """Render how the mission ended.

    Args:
        result: The result.

    Returns:
        A text line.
    """
    done = ", ".join(burn.label for burn in result.executed) or "none"
    left = ", ".join(burn.label for burn in result.scheduled) or "none"
    accepted = " (accepted now)" if result.accepted else ""
    stopped = " Stopped on request." if result.stopped else ""
    return (f"{result.vessel} for \"{result.contract.title}\"{accepted}: burns executed: "
            f"{done}; left as nodes with alarms: {left}.{stopped}")


def _release(game: KrpcSatelliteGame) -> None:
    """Hand the vessel back to the player, if there is one.

    Args:
        game: The game adapter.
    """
    try:
        game.release_controls()
    except Exception:  # noqa: BLE001 - outside flight there is nothing to release
        pass


if __name__ == "__main__":
    sys.exit(main())
