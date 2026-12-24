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
- **Sonos houdt zichzelf gelijk**: spelen meerdere Sonos in dezelfde Music Assistant-groep, dan maakt de bridge er
  vanzelf één Sonos-groep van. In Music Assistant blijven het losse spelers met een eigen volume. Uit te zetten.
- **Meten vanaf de bank**: je Shield en één Sonos piepen 20 seconden tegelijk, elk met een eigen toon. Je telefoon hoort
  het verschil en de bridge zet alle Sonos in één keer goed. Rondlopen per kamer kan ook, als tweede manier.
- **Vertraging bijstellen op gehoor**: één schuif voor alle Sonos samen, of per zone als elke Sonos apart speelt.
- **Lage vertraging**: de Sonos krijgt een vaste, instelbare buffer (standaard 1,5 s). Dat is lager dan bij
  gewone UPnP-streaming en blijft zo, omdat de stream tussen nummers openblijft.
- **Vaste Sonos-groepen**: laat extra Sonos-kamers altijd meespelen met één zone (`members`).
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
3. Hoor je nog een verschil, meet dan vanaf de bank met je telefoon, of verschuif **Vertraging van alle Sonos**.

### Sonos onderling gelijk

Zitten meerdere Sonos-zones in dezelfde Music Assistant-groep, dan haalt één Sonos de stream op en sluiten de andere zich
in Sonos bij hem aan. Haal je een zone uit de groep, dan speelt die weer apart. Er is dan één vertraging: alle Sonos samen
tegenover de andere spelers.

- Komt er tijdens het spelen een kamer bij, dan kan het geluid in die kamer even wegvallen.
- Kiest iemand in de Sonos-app iets anders in een kamer, dan laat de bridge die kamer met rust tot de volgende start.
- Zones met `volume_mode: software` of met eigen `members` doen niet mee en spelen apart.
- Verliest de groep binnen een minuut drie keer de stream, dan speelt elke kamer vanzelf apart, met zijn eigen vertraging.
  Muziek die speelt gaat voor. Na tien minuten, en als de muziek gestopt is, probeert de bridge de groep opnieuw.
- Met de schakelaar **Sonos onderling laten synchroniseren** in de web-UI ga je terug naar elke Sonos apart, met een eigen
  vertraging per zone.

### Meten vanaf de bank

1. Vul `HA_URL` en `HA_TOKEN` in (Home Assistant met de Music Assistant-integratie). Daarmee start de bridge de piepjes.
2. Open op je telefoon `https://<unraid-ip>:8787/calibrate` en accepteer de certificaatwaarschuwing (zelf ondertekend,
   nodig voor de microfoon).
3. Ga zitten waar je luistert, kies je Shield en de Sonos in die kamer, en druk op **Meten**. Andere Sonos-kamers zijn
   zolang stil.
4. Druk op **Toepassen en controleren**. De bridge meet daarna nog een keer. Sluit af met **Klaar**: dat zet het geluid en
   je groepen terug.

De bridge vergelijkt steeds piepjes die vlak na elkaar klinken. De vertraging en de klok van je telefoon tellen daardoor
niet mee, en stukjes die de telefoon van de opname laat vallen ook niet. Hoort hij één speler te zacht, dan zegt hij welke.

Galm is geen probleem: de bridge legt alle piepjes van een speler op elkaar, met hun echo, en zoekt daarin het directe
geluid. Zijn de piepjes het onderling niet eens, dan weigert hij de meting.

De laatste zes opnames (20 seconden geluid uit je kamer) blijven in het geheugen van de bridge, om uit te zoeken waarom een
meting mislukt. Ze worden niet op schijf gezet en zijn weg na een herstart. Iedereen op je netwerk die de bridge kan openen,
kan ze ophalen via `/api/calibration/recordings` en `/api/calibration/recordings/<id>.f32`. Wissen kan met
`curl -X DELETE http://<unraid-ip>:8786/api/calibration/recordings`.

### Tweede manier: rondlopen (alle spelers, alle verdiepingen)

Tijdens deze meting speelt elke Sonos apart. Staat de Sonos-groep aan, dan wordt het midden van de uitkomsten de
vertraging van alle Sonos samen.

1. Vul `HA_URL` en `HA_TOKEN` in (Home Assistant met de Music Assistant-integratie): dan vindt de bridge alle
   spelers en start hij de kalibratie zelf. Zonder Home Assistant speel je
   `http://<unraid-ip>:8786/media/calibration-48000.wav` zelf af in Music Assistant op een groep.
2. Open op je telefoon `https://<unraid-ip>:8787/calibrate` en accepteer de certificaatwaarschuwing (zelf
   ondertekend, nodig voor microfoontoegang). Kies de spelers die samen spelen en een referentie (bijvoorbeeld de
   Shield), en druk op **Microfoon aan en starten**. De bridge zet de spelers in een Music Assistant-groep en speelt
   een track van 25 minuten met tikken op onregelmatige momenten.
3. Meet de **referentie** op je luisterplek, loop dan naar elke kamer (elke verdieping) en meet daar de speler van
   die kamer. Tijdens een meting zet de bridge alle andere spelers even stil (Sonos-zones zelf, andere spelers via
   Home Assistant). Sluit af met de referentie op **dezelfde plek** als in het begin.
4. **Toepassen** zet bij elke Sonos-zone de vertraging zo dat hij op je luisterplek gelijk loopt met de referentie.
   Voor andere spelers toont de pagina hoeveel ze afwijken; die stel je zelf bij in Music Assistant.

Hoe het werkt: je telefoon neemt de hele ronde als één opname op. Omdat de tikken nooit regelmatig zijn, weet de
bridge bij elke meting precies welk stuk van de track je hoorde. Door die stukken te vergelijken valt de vertraging
van je telefoon weg en is geen klokafstemming over wifi nodig. De twee referentiemetingen rekenen ook de kleine
klokafwijking van je telefoon weg. Houd het scherm aan. Wordt de opname toch onderbroken
(telefoontje, scherm uit, pagina herladen), dan blijven je metingen bewaard: meet één al gemeten speler opnieuw op
dezelfde plek en ga verder. Herkent de bridge te weinig tikken, dan luistert de pagina vanzelf tot 21 seconden door.
Mist de telefoon stukjes van de opname, dan rekent de bridge die waar mogelijk terug en waarschuwt anders. Een Sonos die meer
dan 60 ms van de andere afwijkt, past hij niet toe: die meet je opnieuw.
De knop **Toepassen** zegt op hoeveel Sonos-kamers hij werkt, met erbij welke nog geen bruikbare meting hebben.

Bij elke speler staat of hij de track echt krijgt. Een Sonos zonder geluid kun je niet meten; de bridge probeert hem
eerst zelf opnieuw in de groep te zetten. **Stoppen** zet het geluid en je groepen terug zoals ze waren. Sluit je de
pagina, dan doet de bridge dat na 5 minuten zelf.

### Groepen bewaken

Music Assistant haalt een speler uit een groep als hij uitgaat of wegvalt, en zet hem niet terug. Op een lege groep kan
niets spelen: Spotify Connect gooit je er dan uit. Vink in de web-UI onder **Groepen bewaken** aan welke spelers in een
groep horen. Is de groep stil, dan zet de bridge ontbrekende spelers binnen ongeveer een minuut terug. Spelers die uit
staan laat hij met rust (toevoegen zou ze aanzetten); die komen terug als ze aan zijn. Hiervoor zijn `HA_URL` en
`HA_TOKEN` nodig. Wil je een groep blijvend veranderen, pas dan ook hier de vinkjes aan.

### Problemen opsporen

`http://<unraid-ip>:8786/api/logs` toont de laatste 2000 logregels van de bridge. Bij elke verbinding van een Sonos
staat hoeveel er open zijn, en bij het sluiten hoe lang hij duurde en waarom hij stopte.


## Hoe het werkt

```
Music Assistant ──Sendspin (PCM + tijdstempels)──▶ bridge ──WAV/HTTP──▶ Sonos (UPnP)
                                                    ▲                    │
                                                    └── positie-polls ───┘
```

- De bridge synchroniseert zijn klok met Music Assistant via het Sendspin-protocol.
- De Sonos speelt één eindeloze stream (`/stream/<zone>.wav`). Output-sample *n* is hoorbaar op tijdstip
  `p0 + n / rate`.
- Een Sonos vraagt de stream soms meerdere keren tegelijk op en laat er dan een paar vallen. Elke aanvraag krijgt daarom
  een eigen, volledige stream. Valt de laatste weg terwijl er muziek is, dan start de bridge hem na ongeveer een seconde
  opnieuw.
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
| `extra_delay_ms` | 0 | Eigen bijstelling als elke Sonos apart speelt: + = Sonos later, − = eerder |
| `prefill_ms` | 1500 | Buffer in de Sonos. Lager = minder vertraging, hoger = minder haperingen (ZP100: 1000–2000) |
| `startup_latency_ms` | 600 | Eerste schatting, tot de meting rond is |
| `lead_margin_ms` | 400 | Extra marge die aan Music Assistant gevraagd wordt |
| `auto_measure` | true | Latency en drift meten via de Sonos-positie |
| `volume_mode` | sonos | `sonos` (hardware), `software` (samples schalen) of `fixed` |
| `max_volume` | 100 | Maximaal Sonos-volume bij 100 % in Music Assistant |
| `keep_alive` | true | Stream tussen nummers openhouden (stil), voor directe start en behoud van de meting |
| `idle_timeout_s` | 300 | Sonos loslaten na zoveel seconden zonder muziek (0 = nooit) |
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
