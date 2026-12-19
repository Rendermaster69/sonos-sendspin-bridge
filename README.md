# Sonos Sendspin Bridge

Speel [Music Assistant](https://music-assistant.io) **synchroon en lossless** af op Sonos-speakers, ook op oude
S1-modellen zoals de ZP100. Elke Sonos verschijnt in Music Assistant als een
[Sendspin](https://www.sendspin-audio.com)-speler. Je kunt hem dus groeperen met je Shield, tv of andere
Sendspin-spelers, en alles speelt tegelijk.

Draait als één Docker-container (gemaakt voor Unraid), zonder extra hardware.

## Wat het doet

- **Sendspin-speler per Sonos-zone**: Music Assistant ziet `Woonkamer (Sonos bridge)` als gewone speler.
- **Lossless**: ongecomprimeerde PCM (WAV) van Music Assistant tot in de Sonos, 44,1 of 48 kHz. FLAC kan ook.
- **Synchroon met andere spelers**: de bridge weet wanneer elke sample uit de Sonos komt, en geeft precies de audio
  door die Music Assistant voor dat moment heeft gepland.
- **Automatisch meten, zonder microfoon**: de bridge leest de afspeelpositie van de Sonos rond elke secondetik en
  berekent daaruit de latency en de klokdrift. Die wordt per sample gecorrigeerd (één sample overslaan of herhalen,
  dus geen resampling).
- **Rondloop-kalibratie met je telefoon, over alle verdiepingen**: elke Sonos fluit op eigen willekeurige momenten,
  je telefoon loopt gelijk met de klok van de bridge en meet per kamer. De Woonkamer-meting koppelt alles aan de
  Shield; de bridge zet daarna een gedeelde Sonos-correctie plus een fijnafstemming per zone.
- **Extra vertraging per zone**: een schuif van −1000 tot +1000 ms (via de API tot ±5000 ms) om op gehoor bij te
  stellen.
- **Lage vertraging**: de Sonos krijgt een vaste, instelbare buffer (standaard 1,5 s). Dat is lager dan bij
  gewone UPnP-streaming en blijft zo, omdat de stream tussen nummers openblijft.
- **Sonos-groepen**: laat meerdere Sonos-kamers natively meespelen met één zone (`members`).
- **Volume**: via de Sonos-hardware (met een maximum), in software, of vast.
- **Line-in (aux / microfoon met preamp)**: speel de line-in van een Sonos af op andere kamers, als omroep. Gaat via
  Sonos zelf.
- **Web-UI** voor zones, status, vertraging, testtoon, opnieuw meten, line-in en instellingen.
- **Multi-arch image** (amd64/arm64), automatisch gebouwd op GitHub.

## Installatie op Unraid

1. **Docker → Add Container → Template**: plak deze URL bij *Template repositories* (onder *Docker → Template
   repositories*) of gebruik hem direct:
   `https://raw.githubusercontent.com/Rendermaster69/sonos-sendspin-bridge/main/unraid/sonos-sendspin-bridge.xml`

   Handmatig kan ook:
   - Repository: `ghcr.io/rendermaster69/sonos-sendspin-bridge:latest`
   - Network type: **Host**. Dit is nodig voor mDNS en Sonos-discovery.
   - Path: `/config` → `/mnt/user/appdata/sonos-sendspin-bridge`
2. Vul eventueel **Sonos-zones (snelstart)** in, bijvoorbeeld `Woonkamer,Zolder`, en de **Music Assistant URL**.
3. Start de container en open de web-UI: `http://<unraid-ip>:8786`.
4. Voeg zones toe met **Sonos zoeken**, of controleer de snelstart-zones.
5. In Music Assistant verschijnen de spelers vanzelf via mDNS: *Instellingen → Spelers*. Zet ze aan als dat nodig
   is.

**Bijwerken**: GitHub bouwt bij elke push naar `main` een nieuw image. In Unraid klik je op *Check for Updates* en
dan op *Apply update*. Je configuratie blijft staan in `/config`.

> Krijg je bij de eerste keer pullen `unauthorized`? Zet het package dan eenmalig op *Public*: GitHub →
> *Packages* → `sonos-sendspin-bridge` → *Package settings* → *Change visibility*.

## Synchroon met je Shield of tv

1. Maak in Music Assistant een groep (Sendspin-sync) met `Woonkamer (Sonos bridge)` en je *SHIELD Android TV*
   Sendspin-speler.
2. Speel iets af. De Sonos start vanzelf, en de status toont "gemeten" zodra de meting rond is (meestal binnen
   10–20 seconden).
3. Hoor je nog een verschil, stel dan per zone **Extra vertraging** bij, of kalibreer met je telefoon.

### Kalibreren met je telefoon (alle kamers, alle verdiepingen)

1. Open op je telefoon `https://<unraid-ip>:8787/calibrate` en accepteer de certificaatwaarschuwing (zelf ondertekend,
   nodig voor microfoontoegang). Druk op **Kalibratie starten**: alle Sonos-zones fluiten nu af en toe, elk op eigen
   willekeurige momenten. Houd de pagina open en het scherm aan.
2. **Referentiekamer**: speel in Music Assistant `http://<unraid-ip>:8786/media/calibration-48000.wav` af op een
   groep met de Shield en de Sonos van die kamer, ga op je luisterplek staan en druk op **Meet hier**.
3. **Rondlopen**: loop naar elke andere kamer (elke verdieping) en druk daar op **Meet hier**. De telefoon herkent
   zelf welke Sonos het dichtstbij is.
4. **Toepassen**: de bridge zet de *Sonos-correctie voor alle zones* zo dat de referentiekamer gelijk loopt met de
   Shield, en per gemeten zone de *extra vertraging*. Meet daarna gerust een controlerondje.

De vertraging van je telefoon zelf valt weg: die is bij elke meting dezelfde. Gaat het scherm uit of de app naar de
achtergrond, meet dan eerst opnieuw in de referentiekamer (de kalibratietrack hoeft dan niet te spelen).
Sta even ver van beide speakers, of precies op je luisterplek. Elke meter afstand is ongeveer 3 ms geluidslooptijd.

## Hoe het werkt

```
Music Assistant ──Sendspin (PCM + tijdstempels)──▶ bridge ──WAV/HTTP──▶ Sonos (UPnP)
                                                    ▲                    │
                                                    └── positie-polls ───┘
```

- De bridge synchroniseert zijn klok met Music Assistant via het Sendspin-protocol.
- De Sonos speelt één eindeloze stream (`/stream/<zone>.wav`). Output-sample *n* is hoorbaar op tijdstip
  `p0 + n / rate`.
- `p0` en `rate` worden gemeten. De Sonos telt zijn positie in hele seconden. De bridge pollt in korte bursts rond
  elke verwachte tik, zodat elke tik in een venster van ongeveer twee netwerk-rondes valt. Een interval-solver zoekt
  de `p0` en de periode die in alle vensters passen. Dat maakt de meting robuust tegen netwerkjitter en uitschieters.
- Voor elke output-sample zoekt de bridge de audio die Music Assistant voor dat moment had gepland (plus jouw extra
  vertraging). Normaal is dat sample voor sample bit-exact. Drift wordt opgevangen door af en toe één sample over te
  slaan of te herhalen. Bij grote sprongen (seek, nieuwe meting) springt de cursor.
- De bridge vraagt Music Assistant om audio ruim van tevoren (`prefill_ms + lead_margin_ms`), zodat de Sonos-buffer
  altijd gevuld kan worden.

## Instellingen per zone

| Instelling | Standaard | Uitleg |
|---|---|---|
| `speaker` | – | Sonos-kamer of IP die de stream speelt (groepscoördinator) |
| `name` | `<speaker> (Sonos bridge)` | Naam in Music Assistant |
| `members` | `[]` | Extra Sonos-kamers die natively meespelen |
| `extra_delay_ms` | 0 | Eigen bijstelling: + = Sonos later, − = eerder |
| `prefill_ms` | 1500 | Buffer in de Sonos. Lager = minder vertraging, hoger = minder haperingen (ZP100: 1000–2000) |
| `startup_latency_ms` | 600 | Eerste schatting, tot de meting rond is |
| `lead_margin_ms` | 400 | Extra marge die aan Music Assistant gevraagd wordt |
| `auto_measure` | true | Latency en drift meten via de Sonos-positie |
| `volume_mode` | sonos | `sonos` (hardware), `software` (samples schalen) of `fixed` |
| `max_volume` | 100 | Maximaal Sonos-volume bij 100 % in Music Assistant |
| `keep_alive` | true | Stream tussen nummers openhouden (stil), voor directe start en behoud van de meting |
| `idle_timeout_s` | 0 | Sonos stoppen na zoveel seconden stilte (0 = nooit) |
| `takeover` | true | Sonos automatisch starten als Music Assistant afspeelt |
| `codec` | wav | `wav` of `flac` (beide lossless) |
| `sample_rate` | 44100 | 44100 of 48000 |

De algemene instellingen staan in [`config.example.yaml`](config.example.yaml). Omgevingsvariabelen (zie het
Unraid-template) gaan voor het bestand. `HA_TOKEN` uit de omgeving wordt nooit naar `config.yaml` geschreven.

## Line-in en microfoon

Een Sonos met line-in (ZP100, Connect, Port, Five, Amp) kan zijn ingang afspelen op andere kamers. Kies in de web-UI
onder **Line-in** de bron en de doelkamers. Een microfoon met preamp op de line-in werkt zo als omroepinstallatie.
Zet in de Sonos-app bij de line-in de audiocompressie op *Ongecomprimeerd* voor de laagste vertraging (ongeveer
75 ms in plaats van ongeveer 2 s).

**Wat (nog) niet kan:** de line-in-audio van een Sonos naar Music Assistant of Home Assistant Voice sturen. Sonos
stelt die audio niet beschikbaar voor andere apparaten. De bridge kan hem dus niet ophalen. Zie de roadmap.

## Beperkingen

- Een Sonos die de bridge-stream speelt, is bezet: Sonos-app, Spotify-via-Sonos enzovoort onderbreken hem. Met
  `takeover` pakt de bridge hem terug zodra Music Assistant weer speelt.
- De automatische meting gaat ervan uit dat de positie-teller van de Sonos gelijkloopt met het geluid. Een eventuele
  vaste afwijking (meestal enkele ms) haal je weg met kalibratie of extra vertraging.
- Pauze/volgende op de Sonos zelf (knoppen of app) stuurt Music Assistant niet aan.

## Roadmap

- Line-in naar Music Assistant (als Sendspin-bron) of Home Assistant Voice, zodra er een manier is om Sonos-line-in
  af te tappen.
- Home Assistant-integratie: entiteiten voor vertraging en status, met `HA_URL` en `HA_TOKEN`.
- Volumeknoppen op de Sonos terugkoppelen naar Music Assistant-groepsvolume (werkt al per speler).

## Ontwikkelen

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
pytest -q                         # unit tests + end-to-end test met een echte Sendspin-server
python -m sonos_sendspin_bridge --config ./config.yaml
```

De end-to-end-test start een Sendspin-server, laat een zone ermee verbinden en leest de WAV-stream zoals een Sonos.
Hij controleert dat de audio bit-exact aankomt en op ±3 samples op het geplande moment.

## Licentie

MIT
