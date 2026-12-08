# RTR scope and security policy

Rogue Tower Radar (RTR) is a **defensive, software-only, receive-only** platform. These five guarantees are the
project's boundary. They are enforced by automated tests (`tests/test_scope_policy.py`) and must stay true of every
change.

## The five guarantees

1. **Receive-only.** RTR never transmits on cellular bands, never connects to or associates with a base station, and
   never intercepts traffic. It only reads measurements that the operating system already exposes to an ordinary app,
   or measurements supplied by separately operated, licensed test equipment (imported as files). Nothing in RTR drives
   a radio.

2. **No subscriber identities or content.** RTR never collects IMSI, IMEI, MSISDN, phone numbers, SMS or calls. The
   phone collector reads only cell information, coarse location and battery status. Device identifiers in RTR are
   random and are not derived from any hardware or subscriber id. The `measurement_v1` contract has no field for any of
   these.

3. **An alert is risk evidence, not proof.** New sites, maintenance, coverage holes, re-planning and buggy phones can
   produce the same signals as a rogue cell. Every alert names the benign explanations an analyst must rule out. RTR
   does not assert that any physical transmitter is malicious.

4. **Results are measured on simulator data only.** The detection numbers in this project come from RTR-SIM. Real-world
   accuracy is unknown until real incidents are independently labelled. Simulator results and any real-measurement
   results are reported separately and never merged.

5. **No 3GPP compliance claim.** The radio models (propagation, UMa/TR 38.901 terms) are research approximations. RTR
   does not claim conformance to any 3GPP specification.

## What this rules out, on purpose

RTR contains no IMSI catcher, no base-station emulation, no modem/AT control, no SDR transmit path, no SMS or call
access, and no packet interception. These are not missing features to add later; building them is outside the
project's purpose and is refused regardless of authorization. Operating RTR on a network you are responsible for is a
question of your authorization; the capabilities above are simply not part of the tool.

## How the boundary is enforced

| Guarantee | Enforcement |
| --- | --- |
| Receive-only | `tests/test_scope_policy.py` allow-lists the only external commands the collector may run (`termux-telephony-cellinfo`, `termux-location`, `termux-battery-status`, `getprop`) and fails on any transmit/modem/SDR token in the collector, the adapters, ingest, the KML exporter, the whole `rtr_ai` engine and every mapping/preset in `configs/live`. Scanner presets (v0.3) only map CSV files that separately operated, licensed receive-only equipment already wrote; RTR never opens a serial port or sends a command to a modem or SDR |
| No identities/content | the same test denies `termux-sms-*`, `termux-call-*`, `termux-telephony-deviceinfo` and asserts the `measurement_v1` contract has no IMSI/IMEI/MSISDN/SMS/call field |
| Evidence not proof | alert summaries carry the disclaimer (`rtr_ai/incidents.py`, `rtr_live/ai.py`, `service.py`); checked in `tests/ai` and `tests/live` |
| Simulator-only results | evaluation output is labelled synthetic; real labels come only from analyst verdicts, kept in a separate table and never fed to scoring |
| No 3GPP claim | docs state the models are approximations; no code or doc asserts conformance |

## Responsible operation

Collect only from devices you own or whose users gave informed consent. Location is personal data: keep it coarse,
keep retention short, and follow applicable law (for example India's DPDP Act). Operator data and external captures
require authorization for the network concerned.
