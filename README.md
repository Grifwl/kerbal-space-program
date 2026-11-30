# KSP Control

Python tools to monitor and control **Kerbal Space Program** through the
[kRPC](https://github.com/krpc/krpc) mod, built with a hexagonal
(ports and adapters) architecture.

## Career economy monitor

A live web dashboard that tracks your career **funds, science and
reputation** and answers one question: *do contract rewards pay for the
vessels you launch, or are you losing money?*

- Real-time stat tiles and history charts (by real time or Kerbin game time).
- **Mission balance**: contract income minus vessel launch costs, plus
  recoveries and reverts.
- Funds breakdown by cause, cost per vessel, and a ledger of every detected
  event.
- History stored in SQLite, so it survives restarts.

### How events are detected

kRPC exposes balances but not KSP's internal transaction reasons, so the
monitor infers them by comparing consecutive readings:

| Evidence | Event |
|---|---|
| A contract appears among the active ones | Contract accepted (advance) |
| An objective of an active contract is completed (e.g. a tourist reaches a destination) | Contract objective |
| An active contract moves to completed / failed | Contract completed (plus any objectives not paid yet) / failed |
| An active contract disappears | Contract cancelled (penalty) |
| Funds drop when entering flight, or while the vessel is still on the pad | Vessel launch |
| Funds rise when leaving flight for the editor | Launch reverted (refund) |
| Funds rise when leaving flight for the space center / tracking station | Vessel recovery |
| The game time goes back (a flight reverted, an older save loaded) | Everything recorded after that time is discarded (see below) |
| Anything else | Other (milestones, facilities, R&D, strategies…) |

Many contracts (tourism, rescues…) pay per objective rather than on
completion, so the objectives are tracked too and counted as contract
income.

While KSP loads a scene, kRPC can briefly return empty or partial contract
lists. The monitor only trusts contract lists that are identical in two
consecutive readings, and ignores a completely empty list.

Contract amounts are exact. Vessel and "other" amounts are whatever change
the contracts do not explain, so the ledger always adds up to the real
change in your balances. Reputation from contracts is nominal: KSP scales it
non-linearly, and the difference shows up as "Other".

### Requirements

- KSP 1.12.5 with the [kRPC mod 0.8.0](https://github.com/krpc/krpc/releases/tag/v0.8.0)
  installed and its server started.
- Python 3.10+.
- The Python `krpc` client **must match the kRPC mod version**: 0.8.0 changed
  the wire protocol, so clients and servers of different release lines
  cannot talk to each other. It is pinned in `pyproject.toml`; change it
  together with the mod.

### Installation

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

### Usage

1. Start KSP, load your career save and start the kRPC TCP/IP server
   (default port 50000).
2. Run the monitor, with one database per save game:

   ```powershell
   .venv\Scripts\ksp-economy-monitor --db data\my-career.sqlite
   ```

3. Open <http://127.0.0.1:8080>.

The monitor can be started before KSP: it keeps retrying and connects when
the server is available.

To try the dashboard without the game, run a simulated career:

```powershell
.venv\Scripts\ksp-economy-monitor --demo
```

Options: `--krpc-address`, `--krpc-port`, `--interval`
(seconds between readings), `--host` (`0.0.0.0` to view it from another
device on your network), `--port`, `--designs`, `-v`.

The cost per vessel is grouped by **craft design**. KSP forgets which
craft a vessel was built from once it is renamed, so the scripts that
rename what they launch (`ksp-tourism` names each flight "Cruise John
Doe") record it in `data/vessel-designs.json` (`--designs`), e.g.
`{"Cruise John Doe": "Passatgers v1.3"}`. The monitor reads it whenever it
builds the table, so every cruise and its debris add up under
"Passatgers v1.3", including flights recorded before the file had them.
Vessels missing from the file are grouped by their own name.

### Limitations

- Events are detected between two readings (every 2 s by default). If two
  things happen in the same interval, the contract amounts are still exact,
  but the rest is merged into a single event.
- Reverts and loads: when a reading's game time is earlier than the latest
  one seen, the game went back in time (a flight reverted to the launch or
  the editor, a quickload, an older save). Every sample, ledger event and
  paid objective later than that time is deleted, since none of it happened
  any more, and the reading becomes the new reference without being
  compared with the last one (which would invent cancelled contracts and
  odd expenses). What the deleted records do not explain (an event booked a
  little after the moment it really happened, say) is settled as one
  "Difference after going back in time" event, so the totals stay correct.
  A revert to the editor is only noticed on leaving it: the editor still
  reports the game time of the flight.
- Use a separate `--db` file per career. Mixing saves in one database
  produces large, meaningless jumps.

## Vessel recovery

`ksp-recover` recovers every vessel that is worth recovering: stages and
debris that landed or splashed down on Kerbin and, optionally, the vessel
you are flying.

```powershell
.venv\Scripts\ksp-recover --dry-run          # show the plan only
.venv\Scripts\ksp-recover --include-active   # end of mission: recover everything
```

In stock KSP recovering never costs funds: the game pays the value of the
parts and the resources left on board, times a factor that goes from 100% on
KSC grounds to 98% next to it, and down to 10% on the opposite side of
Kerbin. The script estimates that payout with the same formula and recovers a
vessel when:

- KSP says it is recoverable (landed or splashed on Kerbin);
- its estimated value reaches `--min-value` (default 1 fund);
- it is not of a protected type (`base`, `station`, `relay`,
  `space_object`, which are often contract targets; see `--allow-type`);
- it is not the active vessel, unless `--include-active` is given.

Vessels outside physics range (about 2.5 km from the active vessel) cannot
be inspected by kRPC, so their value is unknown. They are recovered anyway,
since recovering cannot lose money, unless `--skip-unknown` is given. The
real payout of each recovery is measured and printed.

Run it from the flight at the end of a mission: the debris is recovered
first, without leaving the flight, and the active vessel last, which ends
the flight and shows KSP's mission summary. It also works from the space
center, for pieces left behind. The script stops if the game changes scene
part way (with kRPC 0.5.x every recovery did).

The economy monitor recognizes these recoveries. Debris (`"X Debris"`,
`"Escombros de X"`) counts towards the vessel it came from.

## Part test assistant

`ksp-part-tests` helps with the "test a part" contracts ("Test X flying
over Kerbin at 2-8 km and 140-270 m/s"). Start it once per game session and
leave it running in its own terminal: it waits for the game, follows every
flight and reconnects if KSP or the kRPC server restarts.

```powershell
.venv\Scripts\ksp-part-tests                            # full assistance
.venv\Scripts\ksp-part-tests --no-throttle --no-run-test # messages only
```

While you design a craft in the VAB or the SPH, it warns (small, red, on
the side) about every pending test whose part is not on the craft: when you
enter the editor, whenever the list changes and every 30 seconds. Adding the
part is confirmed in green.

During a flight it:

- **plans the pending tests** and shows the plan on the side of the screen
  when the flight starts. Tests are ordered along the flight profile
  (launch pad, climb by altitude window, space, landing). Tests whose
  windows overlap are done at the same moment. The plan marks what needs
  another flight: a different body, a second touchdown, or a second
  staging test of the same part when only one copy is on board (staging
  uses it up). A missing part gets a small red warning on the side, only
  while on the launch pad: once flying, contracts for parts the vessel
  does not carry are left for other flights and stay silent;
- **holds the speed window with the throttle** while climbing towards a
  test with a speed range, aiming at 40% of the range (`--speed-aim`). It
  never touches the throttle when descending. Moving the throttle by hand
  gives control back to you for that test. Solid boosters cannot be
  throttled; you are warned if they push the speed over the limit;
- **announces the test altitude** with a banner when the vessel enters the
  altitude window. The banner is yellow when you will have to act;
- **acts when every condition holds**, according to the game itself (the
  contract's sub-objectives):
  - "Run Test" from the part's menu: the assistant presses it and reports
    the completion in green;
  - activate through the staging sequence: a yellow **STAGE NOW** banner
    repeats while you are in the window, and you press space;
  - tests with only a place and no altitude or speed window (on the launch
    pad, landed, splashed down, in orbit...) work the same way: the banner
    says where you are ("STAGE NOW: ... - on the launch pad");
  - "have the part" (haul) objectives: nothing to do, the completion is
    reported in green.

Only tests at Kerbin are assisted. Tests at other bodies usually need
transfers or particular orbits first, so the assistant leaves them to you
entirely, even when you are there: no throttle, no Run Test, no messages
(the editor still warns about their missing parts).

Contract objectives are only available as text, so the assistant reads the
conditions from the objective titles (`"Alt: 2,000m a 8,000m"`,
`"Vel: 140.0m/s a 270.0m/s"`, `"Volando"`...). The formats come from KSP's
code and localization and were checked on a Spanish game; English titles
are recognized too. The speed is the surface speed, as KSP uses it for
these windows in the atmosphere.

## Tourism (suborbital and orbital)

`ksp-tourism` earns funds with the tourism contracts of Kerbin (a
suborbital flight, an orbit, or both), in a loop, until a limit is
reached or no such contract is left:

```powershell
.venv\Scripts\ksp-tourism --craft "Passatgers v1.2" --funds-target 500000 --dry-run
.venv\Scripts\ksp-tourism --craft "Passatgers v1.2" --orbit-test --max-flights 1
.venv\Scripts\ksp-tourism --craft "Passatgers v1.2" --funds-target 500000
.venv\Scripts\ksp-tourism --craft "Passatgers v1.2" --science-target 160
```

The limits, checked before each flight (at least one is needed; the
first one reached stops the campaign):

- `--funds-target`: the funds reach this amount.
- `--science-target`: the science points reach this amount, e.g. the cost
  of the next technology: stop, research it, and run the campaign again.
  Tourism contracts pay no science themselves; it comes indirectly from
  whatever turns their reputation into science (an Administration
  strategy, for instance). In one career that made 13-17 points per
  orbital flight.
- `--max-flights`: this many flights have been flown.

Each flight:

1. **Chooses the tourists.** Only tourism contracts whose every tourist
   wants nothing but a suborbital flight or an orbit of Kerbin (a flyby of
   the Mun, say, rules the contract out). Tourists of contracts
   already accepted board first (contracts with fewer tourists left
   first, so they are completed sooner); the free seats are filled with
   the offers that seat
   the most tourists and earn the most on this flight. Several contracts
   fly together. If KSP refuses an offer (the Mission Control limit of
   active contracts), the flight goes with what was accepted.

   **Contracts bigger than the craft** are accepted too: KSP completes
   and pays each tourist's itinerary on its own, when that tourist is
   recovered, so a contract is flown over several flights. The tourists
   left behind board first on the next flight, and the contract is
   completed with its last tourist. Splitting an offer is chosen when it
   fills more seats or pays more per seat (five tourists at 19,500 each
   beat two pairs at 13,000); between equally paying choices, the one that
   fits exactly wins. `--dry-run` shows who flies now and how many wait.

   **Making room for tourists**: with `--decline-part-tests`, while the
   next flight would leave seats empty, the "test a part" offers are
   declined one at a time: after each one the campaign waits up to
   `--offer-wait` seconds (default 60) for KSP to offer something new and
   plans again. It stops declining when the seats are full, when no
   unwanted offer is left (new ones included), or after `--max-declines`
   (default 10). It then flies if at least one tourist boards, and stops
   otherwise. Declining costs reputation, which the extra tourists more
   than pay back; nothing is declined while the seats can be filled.
   With `--decline-moves`, offers to move a vessel already in space are
   declined in the same way when that vessel is not a probe in the
   `ksp-satellite` registry (`--missions`, default
   `data/satellite-missions.json`) or no longer exists in the game (it
   was renamed, recovered or destroyed); the two options can go together.
   `--dry-run` lists the offers that would be declined.

   **Seats**: on the launch pad the campaign reads how many kerbals the
   craft holds and plans the next flights with that number, minus the
   pilot's seat; a bigger craft fills its new cabins from the second
   flight on. The first flight assumes 4 passenger seats, or `--seats`.
   Tourists that do not fit (a smaller craft than assumed) stay at the
   space center and fly next.

   **Suborbital and orbital tourists fly together**: an orbital flight
   leaves the atmosphere on its way up, which completes the suborbital
   destinations too. The flight is orbital as soon as one tourist on
   board wants an orbit, and suborbital otherwise; the choice of tourists
   is never bent to keep a flight suborbital. `--suborbital-only` leaves
   the orbital tourists alone, for a craft that cannot reach orbit.
2. **Launches the craft** from the launch pad with a pilot and the
   tourists. Pilots take turns (every hired pilot, or the `--pilot` ones in
   that order). The pilot is boarded first, so they sit in the first seat
   of the craft file, normally the command pod.
3. **Flies the hop**: full throttle with the autopilot, straight up for
   the first kilometre and then turning gradually to the east, down to
   `--pitch` (default 80 degrees) at 10 km (`--heading` for another
   direction), so the capsule comes down in the sea instead of on the
   space center: a near-vertical hop falls back almost where it started.
   A lower pitch lands further away. A stage
   is activated when every engine it drops has burnt out (boosters, side
   engines) or when nothing is pushing; the parachute stage is never
   activated on the way up. The engines are cut once the apoapsis passes
   `--apoapsis` (default 75 km) and relit if drag pulls it more than
   500 m below.
   **Air limit**: while the dynamic pressure (thick air and high speed
   together, what makes the air "boil" around the rocket) is above
   `--max-q` (default 20 kPa, like MechJeb's "Limit Q"), the throttle is
   lowered smoothly, down to `--min-throttle` (default 10%), and raised
   again as the air thins. The drag is also kept below the weight
   (`--max-drag`, default 1, i.e. no faster than terminal velocity), but a
   heavy rocket's terminal velocity is about 500 m/s, so that one rarely
   acts. Solid boosters cannot be throttled, so while they burn the limit
   may be passed. `--max-q 0 --max-drag 0` disables both. **Heat
   limit**: higher up the air is too thin for the dynamic pressure limit
   (20 kPa at 25 km is about 1,900 m/s), but a rocket flying fast there
   still heats up; while the hottest part is above `--max-heat` (default
   80%) of the temperature it withstands, the throttle is lowered the
   same way (`--max-heat 0` disables it).
4. **Above 70 km** the vessel is suborbital and the tourists' destination
   is done. The stages above the parachutes are jettisoned, the capsule
   turns its heat shield forward and time warp skips to the reentry.

   **An orbital flight** goes on instead (steps 3 and 4 change):
   - *Launch pad check*: the orbit is only attempted when KSP's vacuum
     delta-v reaches `--orbit-delta-v` (default 3,600 m/s: about 3,400 to
     reach a low orbit, plus the deorbit and a reserve). With less, an
     orbital ascent would spend its fuel sideways and might not even reach
     space. If a tourist on board still has a suborbital destination to
     reach, the vessel flies a suborbital hop instead; otherwise (all of
     them already went suborbital and only miss the orbit) it does not
     take off: it is recovered from the pad, which refunds the launch. In
     both cases the campaign stops.
   - *Ascent*: vertical for the first kilometre, then a gravity turn to
     the east driven by the apoapsis: the pitch drops from 90 degrees in
     proportion to how far the apoapsis has risen, from where it was at
     the end of the vertical climb, and the rocket is horizontal when the
     apoapsis reaches `--orbit` (default 80 km), so the turn adapts to the
     rocket's thrust. `--turn-shape` below 1 (the default) tilts sooner:
     circularizing then costs less, but the rocket spends longer flying
     fast in thick, hot air. `--turn-after-first-stage` keeps the rocket
     vertical until the first stage (the boosters) has been dropped, for a
     long rocket that loses control when they separate while it is
     tilted; climbing straight up for longer costs some delta-v. Same air
     and heat limits and staging as the
     hop. The engines are cut at the target apoapsis and relit if the air
     pulls it more than 500 m below before leaving the atmosphere.
   - *Circularization*: a maneuver node at the apoapsis raises the
     periapsis to the same altitude; the burn is centred on the node and
     eases off at the end. Before it, KSP's own vacuum delta-v must cover
     the circularization, the deorbit burn and 100 m/s of reserve:
     otherwise the vessel is not put into orbit (it could be stranded
     there), comes down as a suborbital flight and the campaign stops.
     If the periapsis is still in the atmosphere after the burn (a long
     burn loses some push past the apoapsis), a prograde top-up with the
     delta-v beyond the deorbit burn and the reserve lifts it out. If no
     orbit is reached and the periapsis only grazes the atmosphere, it is
     lowered to the deorbit periapsis before the engines are jettisoned,
     so the capsule does not skim the atmosphere for orbits on end.
   - *Orbit*: the vessel stays in orbit until the game marks the tourists'
     orbit destinations as reached (after 2 minutes without it, the
     campaign stops and leaves the vessel in orbit for you).
   - *Deorbit*, a **braked reentry** in two burns when the fuel left pays
     for them (both burns and a 30 m/s reserve; else the single burn
     below): at the apoapsis the periapsis is lowered to
     `--brake-periapsis` (default 71 km, just above the atmosphere); at
     that periapsis a second burn lowers it to `--deorbit-periapsis`
     (35 km). The capsule thus enters the air from a 71 x 35 km orbit,
     slower than from the parking orbit and at the usual angle. (Braking
     there with all the spare fuel was tried: the capsule fell in far too
     steeply and crashed.) `--brake-periapsis 0` flies the old single
     burn: a retrograde node at the apoapsis to `--deorbit-periapsis`. The
     stages above the parachutes are only jettisoned after the braking,
     and the landing is as in a suborbital flight. The capsule may come down far from the space
     center, which lowers the vessel's recovery value, not the tourists'
     rewards.

   The log tells how much the circularization costs and the delta-v left;
   if circularizing costs too much, try a lower `--turn-shape`.

   **Solar panels**: on an orbital flight (rescues included) they are
   deployed as soon as the vessel leaves the atmosphere, and folded back
   before the warp to the reentry, half a minute above the air. A panel
   that cannot fold back is reported: the reentry will likely tear it
   off. Suborbital hops leave them folded (they would only open to close
   again).

   **Check a craft first** with `--orbit-test`: every flight goes to
   orbit, but only suborbital tourists board. Tourists recovered without
   reaching their destination do not fail their contract (seen in game):
   they stay at the space center for another flight.
   **RCS**: the RCS is switched on from the launch until the parachutes
   open, so the autopilot can also steer with RCS thrusters (a vessel
   launched by kRPC starts with it off); `--no-rcs` leaves it off. Keep
   an eye on the monopropellant: the autopilot fires the thrusters on
   every correction.

   The flight summary shows how hot the hottest part got while climbing
   and while coming down, as a percentage of the temperature it
   withstands: the margin left before `--max-heat` acts (on the way up)
   or before a part could burn up (on the way down).
5. **Lands**: the parachute stage is activated when KSP rates a parachute
   safe to open (or below 2 km anyway); the game then opens them when it
   is safe. The autopilot keeps the heat shield forward until a canopy
   really opens, then lets go, and physics warp runs under the canopies
   (`--physics-warp`, `--no-warp`) until 200 m above the ground or the
   sea (higher when falling fast): the touchdown happens in real time,
   because under warp it lands harder and breaks landing legs. Landing
   legs and retractable wheels, if the craft has any, are lowered under
   the canopies once slower than 100 m/s: away from the reentry heat and
   long before the ground.
6. **Recovers** the vessel and the pieces of it that landed (same rules as
   `ksp-recover`, but only this craft and its debris, and a kerbal that
   came down under its own parachute after gathering science; other
   landed vessels are left alone). Recovering the tourists completes their itineraries, and
   their contracts once no tourist of them is left waiting. The science
   gathered on the way (see "Gathering science on the way") is paid at
   the same time.

The campaign stops, and asks you to look, when something does not go to
plan: a tourist whose itinerary is not completed after the recovery, a
flight that did not reach space (or orbit, when it had to), no pilot
available, or a vessel lost.

**Ctrl+C** asks the campaign to stop without dropping the vessel: the
flight under way, if any, goes on until it has landed, been recovered and
its tourists paid; then the campaign stops, with no new contract accepted
and nothing launched (pressed while offers are being declined, it stops
before accepting anything). A **second Ctrl+C** stops it at once: the
autopilot lets go, the throttle goes to zero and the vessel is yours, as
it is. A Ctrl+C pressed during a time warp takes effect when the warp
ends.

It never launches while the active vessel is flying. A vessel waiting on the launch
pad with its crew (a flight reverted to launch) is recovered before the
next launch, which refunds it and brings the crew back: launching on top
of it lets KSP recover the crew only half way (it cannot remove the active
vessel), and a pilot ended up missing that way.

You may go on EVA or look at another vessel during a flight: while the
rocket is not the active vessel the script waits and commands nothing
(every control acts on the active vessel, so it would be steering the
kerbal). It carries on when you switch back, so come back in time for
the reentry and the parachutes. A first EVA also pays a milestone; the
flight summary shows it under "recovery and other".

**Game alarms**: before each flight the campaign reads the game's alarm
clock and stops, without accepting or launching anything, when an alarm
goes off within `--alarm-margin` minutes of game time (default 75; `0`
ignores alarms). An orbital flight takes about 45 minutes of game time
from launch to recovery (16 real minutes), some 15 more with the braked
reentry (half an orbit between its two burns), a suborbital hop about 8, and
during a flight nobody would be at the controls to answer the alarm.
Alarms that have gone off and are still in the alarm clock stop it too:
delete them once dealt with. This includes the alarms of
`ksp-constellation`, so the campaign makes way for a relay probe that
has to brake. `--dry-run` shows the alarm that would stop it.

Every launched vessel is renamed on the pad `Cruise <invented name>`
("Cruise John Doe"), so its debris carry its name too; `--vessel-prefix`
changes the first word and `--keep-craft-name` keeps the craft's name.
The craft of each renamed vessel is recorded in `--designs` (default
`data/vessel-designs.json`), so the economy monitor still adds up every
flight of the same craft (see "Career economy monitor").

The craft must have a probe core or a crewed command pod, parachutes in
the last stage, and every decoupler in the stages above it. Run
`--max-flights 1` the first time to check a new craft. Do not run
`ksp-part-tests` with throttle control at the same time: both would
command the throttle.

### Rescuing stranded kerbals

With `--rescue` (a craft with a probe core, such as the HECS), each
flight may also bring home a kerbal stranded in orbit ("Rescata a Samlin
de la órbita de Kerbin"): the rescue already accepted, or else the best
paid offer whose synopsis says the kerbal is in a low orbit ("órbita baja
de Kerbin"), which is accepted. One rescue per flight; the others wait.
With `--max-rescues 2`, a flight whose tourists leave a passenger seat
empty takes on **two** (never more, however many seats are empty):
accepted rescues first, then the best paid offers. It is off by default:
the second rescue may add hours of game time to the flight.

The pod only appears once the contract is accepted. From its orbit come
the launch time, the parking orbit (below the pod, or above it when it is
too low) and how long the flight may take at the worst. The gap between
the two orbits sets how long their phases take to come round, and how
much delta-v the rendezvous costs.

- For a pod in an inclined orbit, the launch waits for the window into
  its plane and cannot choose the phase: the parking orbit keeps 100 km
  from the pod (under 3 hours for the phases to come round in low
  orbit), and the worst case counts that whole wait.
- For a pod in a (nearly) equatorial orbit (within 1 degree), any moment
  puts the craft in its plane, so the launch is **timed for the
  intercept**: the craft reaches orbit about 45 minutes before the
  intercept burn, from a model of the climb measured on the first rescue
  flight. The parking orbit then keeps only 40 km from the pod, which
  saves delta-v and gives a gentler reentry (from 181 km, 100 km above a
  pod at 80 km, the tourist craft lacked 112 m/s and its hottest part
  reached 92% coming down). The wait on the pad is at most some forty
  minutes, and the worst case counts 75 minutes for the intercept.

Both add a lap for the plane change, the transfer, half an hour to close
in and board, and the usual hour of a tourist flight. When a game
alarm goes off within that time, this flight carries the tourists only,
with a pilot, and the rescue stays accepted for the next one.

With two rescues (`--max-rescues 2`), the launch goes for one pod and the craft then flies
from that pod's orbit to the other. The pod reached first is the one that
makes the whole route cheaper in delta-v: the climb to its parking orbit
(nearer it for an equatorial pod, see above), the rendezvous, the plane
change between the two pods (cheaper done in the higher, slower orbit),
the transfer and the deorbit from the last pod. The second rescue adds to
the worst case two laps of the first pod's orbit, up to 6 hours of wait
for the intercept, the transfer and half an hour to board; when an alarm
leaves room for the first rescue only, the second waits, accepted, for a
later flight. Should the craft on the pad have fewer free seats than
planned (its seats are only read there), the second rescue waits too.

A rescue flight goes **without a pilot**: the probe core commands it and
the pilot's seat is left for the rescued kerbal. It also flies when there
are no tourists. Without a rescue, flights take a pilot as usual, whatever
the craft. The flight:

1. waits for the launch window, with the countdown on the game screen and
   in the terminal (as `ksp-satellite`), and climbs on the window's
   heading to the parking orbit. A long wait is spent in the space
   center, before the craft is launched: on the pad its probe core would
   drain the battery, and solar panels give nothing at night (a craft
   left on the pad through the night could not lift off). The craft goes
   to the pad 5 minutes before the window, and checks it still has
   control before the lift-off. A window more than an hour away is not
   waited for: no time warp over an hour, which is time for another
   flight. The rescue (both, with two) stays accepted for a later round
   whose window comes within the hour (it comes back twice a day), and
   this round's tourists fly at once, with a pilot;
2. corrects the plane at the node, burns the intercept at the right
   moment of the parking orbit and matches velocities at the closest
   approach;
3. closes in with short burns and holds still 40 m from the pod. The RCS
   stays off for the whole rescue: turning with it on, the thrusters push
   the craft off its orbit (seen on the first rescue); it comes back on
   afterwards;
4. sends the kerbal out on EVA. A tourist in the command pod first moves
   to a free cabin seat (a Mk1 crew cabin may have no hatch; the pod
   does). The kerbal lets go of the pod's ladder, deploys the jetpack
   (how each control pushes it is measured first), flies to the side of
   the command pod and round it, close to the hull and at several
   heights, until the game reports the hatch, and boards. kRPC does not
   tell where a hatch is, only whether a kerbal is at one, so where the
   game counted the kerbal at a hatch is kept per kind of part in
   `data/hatches.json` (`--hatches`). The kerbal climbing out of the
   stranded pod shows that pod's hatch (often the same kind of pod as the
   craft's), and a kerbal that found a hatch by circling shows that one.
   Once the craft's hatch is known, the craft rolls about its nose
   **before the EVA** until the hatch faces the pod (or the kerbal), the
   SAS holds it there, and the kerbal flies straight to a point 1.5 m in
   front of the hatch and then in; it only circles the part when it
   starts behind the hatch, or when no hatch turns up where expected
   within 20 s (what it then finds replaces the old spot). The craft
   turns before the EVA rather than during it because, once the kerbal
   is the vessel being flown, only the SAS is known to hold the craft.
   If the kerbal
   drifted away, the craft goes to fetch it and the EVA is tried again;
   if that fails too, a message asks you to bring the kerbal aboard by
   hand (jetpack: R; move: WASD, Shift/Ctrl; board: F at the hatch), and
   the script waits until you have;
5. with a second rescue (`--max-rescues 2`), moves the kerbal just picked up from the command
   pod to a passenger cabin (leaving the seat by the hatch free) and flies
   on to the other pod: the plane change at the node, then the intercept.
   Rescue pods in low orbit sit at similar heights, so from one the other
   may take days to come round to the right place; when the intercept is
   more than 6 hours away, the craft first moves to a circular **phasing
   orbit**, above or below, the one that brings it within 6 hours for the
   least delta-v (between pods at 80 and 88 km: 44 m/s on average, 100
   at the worst). Then the velocity match, the close-in and the EVA as
   for the first pod. A rescue given up does not stop the other one;
6. goes on as a tourist orbital flight: the tourists' orbit, the deorbit,
   the landing and the recovery, which completes the rescue contracts.

A rendezvous that cannot be flown (not enough delta-v, no intercept, a
miss wider than 20 km, an approach taking too long) is given up: the
flight comes home with the tourists and the rescue stays accepted. Once
the game completes the rescue contract, the empty pod is discarded, as
the tracking station's "terminate" does (nothing is recovered from it);
`--keep-rescue-pods` leaves it in orbit. A pod is only discarded when its
name leads to exactly one empty vessel; otherwise the script says so and
leaves it to you. The rescued kerbal joins your roster. First
real rescue (Samlin, 80 km pod): the timed launch, the rendezvous and the
hold near the pod worked; the EVA needed help, which led to the changes
above, not yet flown again. Two rescues in one flight have not been flown
yet.

### Gathering science on the way

Unless `--no-science` is given, every flight also gathers the science it
can reach, at the moments when the vessel is calm enough for it:

- **on the launch pad**, before the ignition;
- **during the ascent**, the craft's own experiments only (nobody goes
  out): every 2 seconds the script starts those that pay where the rocket
  is, and at a later look takes their results, closes their doors and
  stores them, without ever holding up the steering. The Science Jr.
  runs at the first place where it pays, since it can only run once per
  flight; once the ascent no longer pays, the next flights run it in
  space;
- **in space**: in orbit once the tourists' orbit is counted, and again
  after the deorbit burn when the reentry is still five minutes away or
  more (two different places over Kerbin);
- **under the parachutes**, every few seconds once the canopies hold the
  capsule below 15 m/s; the physics warp stops while the script works and
  starts again afterwards;
- **on the ground** (or the sea), once the capsule rests.

What pays is read from the game itself: each experiment's science subject
for the place and situation ("EVA Report while flying over Kerbin's
Shores") tells how much of it has already been earned. An experiment runs
when its subject can still pay `--min-science` points (default 1). Each
subject is gathered **once per flight**: the game only adds a result to
its subject when it is recovered, so until then it would still look
unexplored. The game may show its results window each time: it does not
stop anything.

- The craft's own experiments (the pod's crew report, or any science part
  it carries) run without anyone leaving the vessel, and without anyone
  aboard: the command module (a probe core on a rescue flight) runs them.
  Only the crew report needs crew in the part, as the game requires. Once an experiment
  has its result, the doors or cover it opened are closed again (the
  SC-9001 Science Jr.'s doors, the Mystery Goo's cover). With an
  **Experiment Storage Unit** on board, its "Collect All" is used after
  each round of experiments: the experiments are emptied into it, so the
  crew report can run again at the next place (the Science Jr. and the
  Goo cannot: they need a scientist to be reset).
- The **EVA report** and the **surface sample** only exist while a kerbal
  is outside, so the first visit to a place (situation and biome: under
  the parachutes, every biome counts apart) means stepping out to see;
  the place is then remembered for good, in `--science-spots` (default
  `data/science-spots.json`), so later runs do not send anyone out there
  again (delete the file to try every place again). Only these need a kerbal: one
  of the crew goes out, whatever their trade (pilot, scientist,
  engineer), or, on a rescue flight (no crew of its own), the rescued
  kerbal once aboard; never a tourist (the game does not let them).
  - The kerbal holds on to the pod at the hatch while it works, and
    boards again: the data goes into the pod with it, and it is recovered
    with the vessel. It **never lets go on purpose**, not even on the
    ground (a capsule left standing upright would leave it no way back to
    the hatch): the surface sample is taken from the pod's side, when the
    game allows it there. That goes for the launch pad too.
  - Under the parachutes, only 250 m or more above the ground. A kerbal
    that does not catch the pod at all opens its own parachute and lands
    next to the capsule; the flight waits until it is down before ending
    (a kerbal still in the air would be lost at the recovery), and it is
    recovered with the vessel.
  - In space, a kerbal that drifted away is flown back with the rescue's
    jetpack routine. Otherwise, when the hatch refuses the kerbal, a
    message asks you to board it by hand, and the flight waits.

The flight summary adds the science gathered ("science +16.0 from 2
result(s)"), paid by the recovery like the tourists. Not yet flown in
game: watch the first EVAs (whether the kerbal holds on at the hatch under
the parachutes, whether the game allows the surface sample from the
ladder of a landed pod), the Science Jr.'s doors and the storage unit.

## Relay constellation

`ksp-constellation` spreads relay probes evenly around a body (any planet
or moon), all on the same circular orbit, so that a vessel behind the body
keeps its link with Kerbin. You design the carrier with the probes and fly
it into any orbit around the body; the script does the rest:

```powershell
.venv\Scripts\ksp-constellation --body Mun --body-label Muna --dry-run
.venv\Scripts\ksp-constellation --body Mun --body-label Muna
```

It uses a *resonant orbit*, as in
[Eric Meyer's resonant orbit calculator](https://meyerweb.com/eric/ksp/resonant-orbits/):
the carrier flies an orbit whose periapsis is at the altitude of the
constellation and whose period is `(N + 1) / N` times the final one. A
probe that brakes into the circular orbit at the periapsis completes a
lap while the others come back to the periapsis `1 / N` of a lap later,
so the next one lands one slot behind it, and so on.

**The plan.** The number of probes `N` is read from the carrier. The
altitude is the lowest one where each probe sees its two neighbours over
the horizon (`r cos(pi / N) = R`), rounded up to the next 10 km
(`--round`), and never below the atmosphere or the highest mountain. For
6 probes at the Mun: lowest 30.9 km, so 40 km; resonant orbit 40 x 92 km;
24.8 m/s of braking per probe. `--altitude` chooses another one; the plan
warns when the margin before neighbours lose sight is small (6 probes at
Minmus at 10 km keep only 2 degrees: 20 km is safer). The constellation
stays in the plane the carrier arrives in (no plane change).

**The steps.**

1. **Insertion**: at most two burns at the apsides put the carrier on the
   resonant orbit; its period is then trimmed to a tenth of a second.
2. **Release** near the apoapsis, pointing along the orbit normal, one
   probe after another. Each probe gets its probe core as control point,
   the relay type, its antennas deployed, and a name:
   `CA-40-Muna-01 John Doe` (Communication Array, altitude in km, body,
   position on the ring, an invented person's name). The carrier is
   renamed `CA-40-Muna Carrier`. Keep the decouplers' ejection force low.
   Before all this the carrier deploys its own solar panels; those on
   the probes (on a piece a decoupler or docking port sets free with a
   probe core on it) stay folded.
3. **Line-up**: each probe trims its period a little below the resonant
   one (more for higher numbers, `--spacing` metres per lap), which also
   corrects the push of the decouplers: the group stretches forward, ahead
   of the carrier. Once a probe has lined up, it deploys its solar panels
   (never next to the carrier and the other probes). A probe that needed
   no trim, or a run stopped in between, gets them out the next time the
   script takes command of it.
4. **Carrier disposal**: the carrier brakes until its periapsis is under
   the surface (or deep in the atmosphere), 30 degrees off retrograde
   towards the side with fewer probes. A vessel that brakes falls back
   first; the sideways component takes it out of the plane of the group.
5. **One probe per periapsis passage**: the *rearmost* probe of the group
   brakes into the circular orbit, so no other probe is behind it to catch
   up (braking makes a vessel fall back). Its period is trimmed to the
   final one within `--period-tolerance` (0.05 s): probes with different
   periods drift apart forever. It is then renamed with its position on
   the ring (it may swap numbers with a waiting probe). After the first
   one, each waiting probe gets a period within seconds of the resonant
   one, chosen so it reaches the periapsis exactly when its slot comes
   round.

Before each braking the script predicts where the probe would land: a
missed periapsis leaves its slot empty, the next passages fill the next
slots, and the last probe waits the laps it takes for the empty one.

**Waiting.** When the next maneuver is less than `--alarm-after` minutes
of game time away (default 60) and you are on one of the constellation's
vessels, time warp gets there. Otherwise a game alarm is set
`--alarm-lead` minutes before (default 5) and the script waits while you
play. The alarm pauses the game, rings and shows its message; nothing is
commanded until you unpause it. When the time comes:

- on a vessel of the constellation: it goes ahead;
- in the space center or the tracking station: it takes command of the
  vessel it needs (loading the flight scene);
- on another vessel, in a building or an editor: it warns in red, on
  screen and in the log, every 30 s, and commands nothing.

With `--no-wait` it stops once the alarm is set. Every decision is taken
from the orbits in the game, so it can be stopped at any time (Ctrl+C,
closing the game) and run again another day with the same command: it
finds the deployment in progress by the probe names.

At the end it reports each probe's orbit, period error, gap to the next
one and distance from its ideal slot, how long the ring stays in sight
with those period errors, and warns about gaps out of sight or antennas
too weak for the distance between neighbours. `--report` measures an
existing ring.

**The craft.** Each probe needs a probe core (its only one), an engine
pointing the same way as the core, fuel for its braking plus a few m/s,
a relay antenna, and power (batteries and solar panels: the burns may
happen in the shadow, and the batteries alone must last from the release
until the panels come out after the line-up). Hold each probe with a decoupler or a docking port;
stacks work (the outer probe goes first). The carrier's root part should
be its own command part, and it needs fuel for the insertion and for
coming down. Tested in a simulated game (6 probes at the Mun: gaps
60 ± 0.4 degrees, periods within 0.015 s); not yet flown in KSP.

## Satellite positioning

`ksp-satellite` flies a "position a satellite in a specific orbit"
contract around Kerbin: the one already accepted, or (only when none is
pending) the best paid offer, which it accepts.

```powershell
.venv\Scripts\ksp-satellite --craft "Sonda v1" --dry-run
.venv\Scripts\ksp-satellite --craft "Sonda v1"
```

**The orbit.** The contract text gives the apoapsis, periapsis,
inclination and longitude of the ascending node (LAN), and often the
argument of periapsis ("Argumento del Periapsis"), which says where the
periapsis lies inside the plane. KSP 1.12 only checks that one on orbits
more eccentric than 0.05 (read in
`FinePrint.Utilities.VesselUtilities.VesselAtOrbit`). On those, the
apoapsis burn waits for the moment the probe passes the direction the
periapsis must have (at most one lap of the parking orbit: the point of
that burn becomes the periapsis, and the periapsis burn does not move
it); a contract whose text does not give it is left aside. On the other
orbits the periapsis goes wherever it comes cheapest. After each burn the
log also shows the argument of periapsis's deviation when the game checks
it. Nothing is read from or written to the save files.

**The steps.**

1. **Launch window**: the plane of the target orbit passes over the launch
   pad twice per rotation of Kerbin. The craft is launched, renamed
   `Sonda <invented name>` (different from every other vessel,
   `--vessel-prefix`), and waits until the pad is under the plane, with a
   countdown on the game screen and in the terminal. A long wait is spent
   in the space center and the probe only goes to the pad 5 minutes
   before the window, so its probe core does not drain the battery (at
   night the solar panels give nothing); it checks it still has control
   before the lift-off. Time warp runs fast at first and slows down as
   the moment nears, and the last 10 seconds run in normal time. It then
   climbs on the heading of the plane, corrected
   for the speed Kerbin's rotation already gives it (a polar orbit:
   355.6° northwards or 184.4° southwards, the first window that comes).
   This saves almost the whole plane change (216 m/s for a 5.4 degree
   orbit from an equatorial one). `--no-launch-window` launches east at
   once.

   A window further than `--alarm-threshold` (plus 15 minutes) is waited
   for like a far burn: the contract is accepted, a game alarm is set 15
   minutes before the window, and the flight turn is given up meanwhile,
   so the other scripts may fly (time is not warped: see the flight turn
   below). When the alarm goes off the script takes the turn back, works the window
   out again and launches. Stopped while waiting, the contract stays
   accepted and the next run launches for it.
2. **Parking orbit**: gravity turn driven by the apoapsis, air limits and
   staging as in the orbital tourist flights, circular orbit at `--orbit`
   (80 km). The turn defaults to `--turn-shape 0.6`, flatter than the
   proportional one, which cost 979 m/s of circularization on the first
   flight. Above the atmosphere the fairings are jettisoned; in orbit
   the solar panels and antennas are deployed. The RCS stays off for
   the whole flight and is switched off before every burn: with it on,
   the thrusters fire while the probe turns and push it off its orbit. Stages below the last one that
   ignites an engine are never activated.
3. **Plane change**: at the node where the parking orbit crosses the
   target plane, a burn turns the velocity into it (usually a few m/s
   after a launch window). The orbit KSP predicts after the node is checked
   against the target plane before burning.
4. **Raise apoapsis**: a prograde burn, at the first moment after the
   plane change, puts the far side of the orbit at the target apoapsis.
5. **Raise periapsis**: at that apoapsis, a prograde burn puts the near
   side at the target periapsis.

Both burns stop as soon as the real orbit reaches the target altitude.
High contract orbits can lie within reach of the Mun's sphere of
influence, so before the apoapsis burn both burns are planned as nodes and
KSP's prediction is read: the transfer must not meet the Mun before the
periapsis burn, and the final orbit should not meet it either. The
transfer waits whole laps of the parking orbit until both are clear
(`--max-encounter-laps`, 20); failing that, it takes the first lap whose
final orbit only meets the Mun an hour or more after the last burn (the
contract completes after ten seconds in the orbit) and warns that the Mun
will pull the satellite away later.

After each burn the log shows the orbit and its deviation from the target
as the game measures it (Pe and Ap relative to their mean, inclination over
90°, LAN over 360°; the contract's tolerance is not in its text, 7% on the
one seen in game). The log is also appended to `data/ksp-satellite.log`
(`--log-file`), to look at a flight afterwards.

**Burns and alarms.** A burn due within `--alarm-threshold` minutes of
game time (default 60) is executed at once, with time warp. A later one,
and the ones after it, are left as maneuver nodes, each with a game alarm
`--alarm-lead` minutes (5) before its burn that pauses the game, rings and
shows its message, so you do not miss it. The script then waits while you
play, and when the alarm time comes it executes the burn itself (planning
it again from the real orbit):

- with the probe active, it goes ahead as soon as you unpause the game;
- from the space center or the tracking station, it switches to the probe;
- while you fly another vessel, or are in a building or an editor, it
  takes nothing from you: it warns on screen and in the log every 30 s
  until you switch to the probe or go to the space center.

Before every wait, and once the last burn is done, the script checks that
the sun reaches the solar panels: time warp freezes the attitude, and a
probe with fixed side panels left pointing at its last burn, with the sun
on its roof, drained its battery over a 13 h wait. It reads the light the
game says each panel gets (tracking panels get 15 s to swing to the sun);
only when the probe is in sunlight and its best-lit panel gets less than
half the light is the probe turned, the least it takes, to put the sun on
its sides. With tracking panels it is hardly ever needed. The log then
shows what the panels make and the battery; in the planet's shadow it only
says so, and panels that make nothing in the sunlight get a warning on
screen too, to check before a long warp.

`--no-wait` stops instead once the nodes and alarms are set, for you to
execute them (by hand or with MechJeb's "execute next node"). With an
80 km parking orbit the first burns usually come within the hour; the last
one, half an orbit later, is hours away.

**Resuming.** For a contract already accepted whose probe is in orbit,
the script carries on with that probe instead of launching another: after
a run stopped while waiting, the game closed meanwhile, or a burn flown by
hand. Each launched probe is recorded against its contract in
`--missions` (default `data/satellite-missions.json`, keyed by the orbit
the contract asks for, since kRPC gives contracts no lasting identifier),
and that record decides which probe is resumed. A contract with no record
(a probe launched before the registry) falls back on the plane: a probe
of ours, named with `--vessel-prefix`, within 2 degrees of the contract's
plane and recorded for no other contract; that is only trusted for orbits
inclined 2 degrees or more, as near the equator every probe would match. It switches to the probe, works out from its orbit what is left
(plane change, apoapsis, periapsis) and plans it from there. Once both
apsides are up, small trim burns at the apsides bring them within 1% of
the contract's (a few m/s). A nudge of a few m/s never goes before a big
apsis burn, though: on a high orbit it would cost a whole lap of waiting. `--dry-run` says when it would resume.

**Moving a probe.** With no contract under way, offers to move a vessel
already in space ("Posiciona Sonda Jennifer Pena en una órbita
ajustada...") are looked at before launching a new probe. Only probes in
the `--missions` registry (launched or moved for satellite contracts) that
still exist may be moved. An offer to move any other vessel, such as a
relay, a satellite you placed for your own needs or a probe renamed by
hand, or a vessel that no longer exists, is declined, so that KSP offers
something else in its place (`ksp-tourism --decline-moves` applies the
same rule). The vessel is read from the contract's "Estate al mando de
..." objective, which keeps the name it had when the contract was
generated: such a contract is never mistaken for a new-satellite one
once its vessel is renamed or gone. The registry also keeps the delta-v
each probe had left the last time the script flew it (a probe from
before the registry is switched to once to measure it). An offer whose
probe lacks the fuel (the plane change and the apsis burns of the move,
plus 10% and 20 m/s) is declined; the best paid one it can fly is
accepted, and the probe flies to the new orbit: plane change, then apsis
burns either way, executed or left with alarms as usual. Without such an
offer, a new probe is launched for the best new-satellite offer.
`--dry-run` shows what would happen to each offer.

Game alarms going off before the probe would be in orbit (the launch
window plus `--alarm-margin` minutes) stop the script before it accepts or
launches anything. Ctrl+C before the lift-off (during the countdown too)
calls the launch off and leaves the vessel on the pad; afterwards the
climb or burn under way is finished and the remaining burns are left as
nodes with alarms (also while waiting for an alarm). A second Ctrl+C stops
at once.

**The craft.** A probe core with power, the parts the contract asks for
(an antenna, a power source...), and enough delta-v: for a 10,000 km orbit,
about 1,200 m/s after the parking orbit. Tested in a simulated game; not
yet flown in KSP.

## Sharing the game between scripts

`ksp-tourism`, `ksp-satellite` and `ksp-constellation` can run at the
same time: they take turns at the game through a small shared file,
`data/flight-lock.json` (`--flight-lock` to use another one).

- **One flies at a time.** A script holds the *turn* while it launches,
  climbs, burns or does an EVA; the others wait for it ("Waiting for the
  turn: ksp-tourism: Passatgers v1.5 flight 3"). They queue in the order
  they asked, so a script that gives the turn up and asks again at once
  goes to the back. The tourist campaign takes it for each round and gives
  it up once the vessel is recovered.
- **Waiting for an alarm frees the game.** When a script has to wait for a
  far maneuver (a satellite's apsis burn, a constellation's periapsis
  passage, a rescue craft's intercept of a second pod), it sets its game
  alarm, records its vessel as **parked** and gives the turn up: the other
  scripts may launch, switch vessels and burn meanwhile. **It never warps
  time towards its alarm**: the time until then is yours and the other
  scripts' flights'. Warp by hand if you wish; the alarm stops the warp.
- **The alarm takes the game back.** Script alarms pause the game, ring
  and show their message, in case you are not watching. The script is,
  so when its alarm goes off it unpauses the game, removes the alarm and
  takes command, as long as the turn is free and you are in the space
  center, the tracking station or on a vessel that is the script's own,
  parked or left by a script. If another script is in the middle of a
  flight, the game is unpaused for it and the script waits for the turn.
  If you are flying another vessel yourself, the pause stays for you and
  a warning repeats on screen until you switch to the vessel or go to the
  space center. Either way the maneuver is planned again from the real
  orbit: a burn whose moment went by is not flown late.
- **No flight is taken from you.** Before launching or switching vessels,
  a script checks that the active vessel is not in the middle of a flight
  (in the air or in space), unless a script parked it or left it in orbit
  (a satellite or constellation run that ends leaves its vessel active in
  orbit, recorded as *left*; once you switch to something else that no
  longer counts).
- **Parked maneuvers come first.** A script does not start a job that
  would still hold the turn when another script's parked vessel is due: a
  tourist round (75 minutes), a rescue flight (its worst case), a satellite
  launch (the wait for the window, the climb and the near burns) or a
  constellation run (its maneuvers and the warps between them). It gives
  the turn up and waits until that script has flown its maneuver and
  parked again (or finished), without warping either.
  A rescue in that case waits for a later round and the tourists fly
  alone, with a pilot.
- **Alarms of waiting scripts are theirs.** The alarm checks before a
  launch (`--alarm-margin`) ignore the alarms of parked scripts: those
  scripts take the game back by themselves. The second rescue of a flight
  (`--max-rescues 2`) is no longer postponed by alarms, since its long
  wait is parked.
- **A script that stops blocks nobody.** Each script renews its entries
  every 5 seconds; an entry not renewed for 30 seconds (a crash, a closed
  window) is ignored.

## Architecture

```
src/ksp_control/
├── domain/              Pure model and rules (no I/O)
│   ├── model.py         Snapshots, contracts, resources, ledger events
│   ├── ledger.py        Snapshot diff -> events; ledger summary
│   ├── recovery.py      Recovery value estimate and recovery decisions
│   ├── part_tests.py    Part test requirements, flight plan, speed governor
│   ├── tourism.py       Tourism contract choice and missions, pilot turns,
│   │                    ascent rules, orbital mechanics
│   ├── constellation.py Relay ring plan, resonant orbit, transfers, Kepler
│   │                    propagation, slots and probe names
│   ├── satellite.py     Satellite contracts, plane change, transfer, launch window
│   ├── rescue.py        Rescue contracts, intercept, phasing, approach, jetpack,
│   │                    hatch spots and rolling a hatch to face the kerbal
│   ├── flight_turn.py   The turn the scripts share: holder, parked and left vessels
│   └── science.py       Science subjects, situations, what is worth running
├── application/         Use cases + ports
│   ├── ports.py         GameTelemetryPort, EconomyRepositoryPort, FleetPort,
│   │                    PartTestGamePort, TourismGamePort, ConstellationGamePort,
│   │                    SatelliteGamePort, RescuePort, SciencePort,
│   │                    VesselDesignsPort, FlightTurnPort, TurnGamePort,
│   │                    HatchBookPort
│   ├── economy_monitor.py
│   ├── vessel_recovery.py
│   ├── part_test_assistant.py
│   ├── tourism_flight.py      Flies a suborbital hop or an orbit, and lands
│   ├── tourism_campaign.py    Contracts -> launch -> flight -> recovery loop
│   ├── relay_constellation.py Carrier -> resonant orbit -> release -> one probe per lap
│   ├── satellite_flight.py    Flies a probe to a parking orbit, executes node burns
│   ├── satellite_mission.py   Contract -> window -> launch -> burns or nodes + alarms
│   ├── countdown.py           Launch window countdown with stepped time warp,
│   │                          off the pad for long waits
│   ├── flight_turn.py         Take the turn, park for an alarm, take the game back
│   ├── rescue_operation.py    Rendezvous with a stranded kerbal's pod, EVA, boarding
│   └── science_collection.py  Experiments that pay, EVAs for science, spots tried
├── adapters/
│   ├── game/            kRPC telemetry, fleet, part tests, tourism, constellation and
│   │                    satellites; contract text parsing; simulated telemetry
│   ├── names.py         Invented people's names (Faker) for vessels
│   ├── persistence/     sqlite_repository.py, json_vessel_designs.py,
│   │                    json_flight_turn.py (the shared turn file),
│   │                    json_hatches.py (where each part's hatch is)
│   ├── polling.py       Background loop (driving adapter)
│   └── web/             Flask API + static dashboard (driving adapter)
└── entrypoints/         Composition roots (runnable scripts)
```

Only `adapters/game/krpc_connection.py` imports `krpc`. New scripts (for
example, ones that fly a vessel) add their own use cases and ports, and reuse
the same adapters where possible.

## Tests

```powershell
.venv\Scripts\python -m pytest
```
