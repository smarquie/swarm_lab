# Joint-reasoning problems: examples by difficulty level

Each level is (chain length, number of distractor facts). Every problem shown meets J1 to J7 (checked).

## L2-d0, example 1

9 verified records over 8 agents; answer: **Sallow**; witnesses favour Rendell.

```
One morning at the records office in Mossbank, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Nethery, Orrin, Thorne, Rendell, Marlow, Sallow

Witness statements:
- [SW5Y] A witness who is right 80% of the time says the person responsible has a beard.
- [XVDC] A witness who is right 70% of the time says the person responsible wears glasses.
- [NVLI] A witness who is right 75% of the time says the person responsible is left-handed.

Verified records:
- [32ZW] Thorne signed out at 10:35.
- [3WPS] The person responsible left the site in a taxi.
- [9QH4] Nethery signed out at 10:10.
- [DG8Y] Orrin left the site in a van.
- [EBQB] Sallow signed out at 9:45.
- [RNI9] Marlow left the site on a bicycle.
- [SUTS] Rendell signed out at 10:15.
- [ZJ9Q] The person responsible signed out before 9:55.
- [ZNRA] Sallow left the site in a taxi.
```

Decisive combinations (each rules out one rival):

- Rendell: [ZJ9Q] (agent 4) + [SUTS] (agent 2)
- Thorne: [ZJ9Q] (agent 4) + [32ZW] (agent 3)
- Nethery: [ZJ9Q] (agent 4) + [9QH4] (agent 7)
- Marlow: [3WPS] (agent 1) + [RNI9] (agent 5)
- Orrin: [3WPS] (agent 1) + [DG8Y] (agent 6)

What each agent holds:

- agent 1: The person responsible left the site in a taxi.
- agent 2: Rendell signed out at 10:15.
- agent 3: Sallow left the site in a taxi.; Thorne signed out at 10:35.
- agent 4: The person responsible signed out before 9:55.
- agent 5: Marlow left the site on a bicycle.
- agent 6: Orrin left the site in a van.
- agent 7: Nethery signed out at 10:10.
- agent 8: Sallow signed out at 9:45.

## L2-d0, example 2

9 verified records over 8 agents; answer: **Corran**; witnesses favour Iverson.

```
One morning at the records office in Tamberly, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Jessop, Corran, Rendell, Alder, Iverson, Yarrow

Witness statements:
- [69FO] A witness who is right 80% of the time says the person responsible drives a red car.
- [LAU1] A witness who is right 85% of the time says the person responsible is left-handed.
- [3XE4] A witness who is right 80% of the time says the person responsible speaks French.

Verified records:
- [5UQ1] The person responsible signed out before 10:55.
- [8UKF] The person responsible was working in the north wing that morning.
- [AZN2] Iverson signed out at 11:00.
- [BGN5] Yarrow was working in the east wing that morning.
- [G17I] Rendell was working in the east wing that morning.
- [NHIZ] Corran was working in the north wing that morning.
- [O8DX] Corran signed out at 10:50.
- [RLQ1] Jessop signed out at 11:20.
- [XVUC] Alder was working in the south wing that morning.
```

Decisive combinations (each rules out one rival):

- Rendell: [8UKF] (agent 6) + [G17I] (agent 8)
- Yarrow: [8UKF] (agent 6) + [BGN5] (agent 1)
- Alder: [8UKF] (agent 6) + [XVUC] (agent 5)
- Jessop: [5UQ1] (agent 7) + [RLQ1] (agent 4)
- Iverson: [5UQ1] (agent 7) + [AZN2] (agent 2)

What each agent holds:

- agent 1: Yarrow was working in the east wing that morning.
- agent 2: Iverson signed out at 11:00.; Corran signed out at 10:50.
- agent 3: Corran was working in the north wing that morning.
- agent 4: Jessop signed out at 11:20.
- agent 5: Alder was working in the south wing that morning.
- agent 6: The person responsible was working in the north wing that morning.
- agent 7: The person responsible signed out before 10:55.
- agent 8: Rendell was working in the east wing that morning.

## L2-d4, example 1

11 verified records over 8 agents; answer: **Corran**; witnesses favour Garrow.

```
One morning at the records office in Saltmarsh, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Corran, Garrow, Iverson, Dunmore, Halden, Yarrow

Witness statements:
- [S36K] A witness who is right 80% of the time says the person responsible is left-handed.
- [GBPA] A witness who is right 60% of the time says the person responsible smokes.
- [JZI8] A witness who is right 65% of the time says the person responsible walks with a limp.

Verified records:
- [5NOZ] Yarrow signed out at 9:35.
- [6RGV] Dunmore borrowed a ladder from the stores.
- [DCIP] Halden signed out at 9:35.
- [E81Q] Halden made two phone calls from the lobby.
- [HGBQ] Iverson was working in the south wing that morning.
- [IWOW] Garrow had a meeting at noon.
- [KLWO] Garrow was working in the west wing that morning.
- [QXNL] Halden signed the visitor book in blue ink.
- [ST80] Dunmore signed out at 10:05.
- [UU3P] The person responsible signed out after 10:15.
- [ZEW7] The person responsible was working in the river wing that morning.
```

Decisive combinations (each rules out one rival):

- Yarrow: [UU3P] (agent 6) + [5NOZ] (agent 2)
- Halden: [UU3P] (agent 6) + [DCIP] (agent 7)
- Dunmore: [UU3P] (agent 6) + [ST80] (agent 7)
- Garrow: [ZEW7] (agent 1) + [KLWO] (agent 6)
- Iverson: [ZEW7] (agent 1) + [HGBQ] (agent 5)

What each agent holds:

- agent 1: The person responsible was working in the river wing that morning.
- agent 2: Yarrow signed out at 9:35.
- agent 3: Halden made two phone calls from the lobby.
- agent 4: Dunmore borrowed a ladder from the stores.
- agent 5: Halden signed the visitor book in blue ink.; Iverson was working in the south wing that morning.
- agent 6: Garrow was working in the west wing that morning.; The person responsible signed out after 10:15.
- agent 7: Dunmore signed out at 10:05.; Halden signed out at 9:35.
- agent 8: Garrow had a meeting at noon.

## L2-d4, example 2

13 verified records over 8 agents; answer: **Ellery**; witnesses favour Nethery.

```
One morning at the records office in Penrick, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Varga, Yarrow, Iverson, Nethery, Ellery, Fenwick

Witness statements:
- [11U5] A witness who is right 70% of the time says the person responsible wears glasses.
- [FCH1] A witness who is right 65% of the time says the person responsible drives a red car.
- [ESE4] A witness who is right 85% of the time says the person responsible smokes.

Verified records:
- [4EGX] Yarrow arrived by train.
- [4LFE] The person responsible signed out after 10:00.
- [5Q9X] Varga made two phone calls from the lobby.
- [6MAR] Ellery was working in the river wing that morning.
- [6NFJ] Nethery signed the visitor book in blue ink.
- [E311] Varga signed out at 9:45.
- [VDVN] Nethery used the service lift.
- [VUNW] Ellery signed out at 10:40.
- [WE2K] Iverson signed out at 9:45.
- [X5P2] Yarrow signed out at 9:45.
- [XBW6] The person responsible was working in the river wing that morning.
- [Y2NL] Fenwick was working in the east wing that morning.
- [ZL5Q] Nethery was working in the west wing that morning.
```

Decisive combinations (each rules out one rival):

- Iverson: [4LFE] (agent 6) + [WE2K] (agent 2)
- Yarrow: [4LFE] (agent 6) + [X5P2] (agent 5)
- Varga: [4LFE] (agent 6) + [E311] (agent 1)
- Fenwick: [XBW6] (agent 4) + [Y2NL] (agent 8)
- Nethery: [XBW6] (agent 4) + [ZL5Q] (agent 2)

What each agent holds:

- agent 1: Varga signed out at 9:45.; Yarrow arrived by train.
- agent 2: Nethery was working in the west wing that morning.; Iverson signed out at 9:45.
- agent 3: Nethery signed the visitor book in blue ink.
- agent 4: Varga made two phone calls from the lobby.; The person responsible was working in the river wing that morning.
- agent 5: Yarrow signed out at 9:45.
- agent 6: The person responsible signed out after 10:00.; Ellery was working in the river wing that morning.
- agent 7: Nethery used the service lift.; Ellery signed out at 10:40.
- agent 8: Fenwick was working in the east wing that morning.

## L2-d8, example 1

16 verified records over 8 agents; answer: **Kestrel**; witnesses favour Orrin.

```
One morning at the records office in Calder Rise, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Orrin, Rendell, Quarry, Iverson, Kestrel, Halden

Witness statements:
- [C79K] A witness who is right 80% of the time says the person responsible wears glasses.
- [J6XI] A witness who is right 85% of the time says the person responsible smokes.
- [O0IS] A witness who is right 60% of the time says the person responsible drives a red car.

Verified records:
- [1H41] Orrin had a meeting at noon.
- [4GQ6] Rendell ordered lunch from the canteen.
- [63N7] Kestrel parked in the east car park.
- [8Q71] Quarry used the service lift.
- [9W72] Halden signed out at 10:00.
- [D1VO] Rendell signed out at 9:45.
- [E5GB] The person responsible signed out after 10:20.
- [EFMZ] Kestrel signed the visitor book in blue ink.
- [G51V] Kestrel signed out at 10:30.
- [GGTU] Halden ordered lunch from the canteen.
- [JEPD] Quarry parked in the east car park.
- [QFNM] The person responsible left the site on foot.
- [QXEZ] Quarry signed out at 9:45.
- [RBM4] Iverson left the site in a taxi.
- [TDN8] Orrin left the site in a taxi.
- [Y9DE] Quarry had a meeting at noon.
```

Decisive combinations (each rules out one rival):

- Quarry: [E5GB] (agent 7) + [QXEZ] (agent 6)
- Halden: [E5GB] (agent 7) + [9W72] (agent 6)
- Rendell: [E5GB] (agent 7) + [D1VO] (agent 3)
- Iverson: [QFNM] (agent 2) + [RBM4] (agent 1)
- Orrin: [QFNM] (agent 2) + [TDN8] (agent 5)

What each agent holds:

- agent 1: Iverson left the site in a taxi.; Quarry used the service lift.
- agent 2: Kestrel signed the visitor book in blue ink.; The person responsible left the site on foot.
- agent 3: Rendell signed out at 9:45.; Rendell ordered lunch from the canteen.
- agent 4: Halden ordered lunch from the canteen.; Quarry parked in the east car park.
- agent 5: Orrin left the site in a taxi.; Quarry had a meeting at noon.
- agent 6: Halden signed out at 10:00.; Quarry signed out at 9:45.
- agent 7: The person responsible signed out after 10:20.; Kestrel signed out at 10:30.
- agent 8: Kestrel parked in the east car park.; Orrin had a meeting at noon.

## L2-d8, example 2

16 verified records over 8 agents; answer: **Yarrow**; witnesses favour Varga.

```
One morning at the records office in Lindqvist Bay, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Halden, Corran, Varga, Ellery, Marlow, Yarrow

Witness statements:
- [C2VL] A witness who is right 80% of the time says the person responsible has a tattoo on the hand.
- [AHK5] A witness who is right 65% of the time says the person responsible walks with a limp.
- [H0Q4] A witness who is right 75% of the time says the person responsible owns a dog.

Verified records:
- [002A] Marlow borrowed a ladder from the stores.
- [0LGC] Yarrow left the site on the bus.
- [4ZY9] Ellery left the site on a bicycle.
- [5D12] Marlow left the site on foot.
- [8L47] Corran signed out at 10:15.
- [914Z] Halden left the site on foot.
- [AYI4] Varga parked in the east car park.
- [FKSK] Varga signed out at 10:15.
- [FO74] The person responsible signed out after 10:40.
- [HPIO] Halden ordered lunch from the canteen.
- [PHBT] Ellery parked in the east car park.
- [ROBZ] Corran signed the visitor book in blue ink.
- [SI6Q] The person responsible left the site on the bus.
- [T1EC] Halden borrowed a ladder from the stores.
- [X81Q] Varga ordered lunch from the canteen.
- [ZMQY] Ellery borrowed a ladder from the stores.
```

Decisive combinations (each rules out one rival):

- Marlow: [SI6Q] (agent 5) + [5D12] (agent 4)
- Halden: [SI6Q] (agent 5) + [914Z] (agent 6)
- Ellery: [SI6Q] (agent 5) + [4ZY9] (agent 7)
- Corran: [FO74] (agent 2) + [8L47] (agent 3)
- Varga: [FO74] (agent 2) + [FKSK] (agent 4)

What each agent holds:

- agent 1: Corran signed the visitor book in blue ink.; Halden ordered lunch from the canteen.
- agent 2: Ellery parked in the east car park.; The person responsible signed out after 10:40.
- agent 3: Halden borrowed a ladder from the stores.; Corran signed out at 10:15.
- agent 4: Varga signed out at 10:15.; Marlow left the site on foot.
- agent 5: The person responsible left the site on the bus.; Ellery borrowed a ladder from the stores.
- agent 6: Varga parked in the east car park.; Halden left the site on foot.
- agent 7: Ellery left the site on a bicycle.; Varga ordered lunch from the canteen.
- agent 8: Yarrow left the site on the bus.; Marlow borrowed a ladder from the stores.

## L3-d0, example 1

10 verified records over 8 agents; answer: **Jessop**; witnesses favour Birch.

```
One morning at the records office in Mossbank, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Sallow, Garrow, Jessop, Birch, Whitlow, Dunmore

Witness statements:
- [21SC] A witness who is right 80% of the time says the person responsible is left-handed.
- [0V3R] A witness who is right 65% of the time says the person responsible walks with a limp.
- [ICFY] A witness who is right 70% of the time says the person responsible drives a red car.

Verified records:
- [18K6] Jessop left the site on the bus.
- [I5IL] Dunmore signed out at 9:55.
- [JL5L] The person responsible signed out after the shift change.
- [LQ7N] Birch left the site on a bicycle.
- [MKWK] Whitlow left the site on foot.
- [PU9S] Sallow left the site on foot.
- [R7YE] The shift change was at 10:00.
- [RCH9] Garrow signed out at 9:35.
- [VNPE] The second caller left the site on the bus.
- [X1YJ] The person responsible left the site the same way as the second caller.
```

Decisive combinations (each rules out one rival):

- Whitlow: [X1YJ] (agent 2) + [VNPE] (agent 8) + [MKWK] (agent 3)
- Sallow: [X1YJ] (agent 2) + [VNPE] (agent 8) + [PU9S] (agent 7)
- Birch: [X1YJ] (agent 2) + [VNPE] (agent 8) + [LQ7N] (agent 4)
- Dunmore: [JL5L] (agent 5) + [R7YE] (agent 7) + [I5IL] (agent 3)
- Garrow: [JL5L] (agent 5) + [R7YE] (agent 7) + [RCH9] (agent 6)

What each agent holds:

- agent 1: Jessop left the site on the bus.
- agent 2: The person responsible left the site the same way as the second caller.
- agent 3: Whitlow left the site on foot.; Dunmore signed out at 9:55.
- agent 4: Birch left the site on a bicycle.
- agent 5: The person responsible signed out after the shift change.
- agent 6: Garrow signed out at 9:35.
- agent 7: The shift change was at 10:00.; Sallow left the site on foot.
- agent 8: The second caller left the site on the bus.

## L3-d0, example 2

11 verified records over 8 agents; answer: **Ellery**; witnesses favour Birch.

```
One morning at the records office in Ostrava Vale, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Garrow, Quarry, Jessop, Birch, Ellery, Fenwick

Witness statements:
- [5FEJ] A witness who is right 60% of the time says the person responsible drives a red car.
- [LB43] A witness who is right 65% of the time says the person responsible speaks French.
- [679N] A witness who is right 80% of the time says the person responsible has a tattoo on the hand.

Verified records:
- [1BMH] The courier left the site on the bus.
- [2SGQ] Birch signed out at 10:05.
- [3PQ3] Ellery signed out at 9:05.
- [6PCR] Quarry left the site on a bicycle.
- [7K58] Ellery left the site on the bus.
- [FFAJ] Jessop signed out at 9:50.
- [FNPI] Fenwick left the site in a van.
- [GOF8] The person responsible signed out before the fire alarm sounded.
- [R4AE] The fire alarm sounded at 9:30.
- [RE3E] Garrow left the site in a taxi.
- [W21O] The person responsible left the site the same way as the courier.
```

Decisive combinations (each rules out one rival):

- Quarry: [W21O] (agent 8) + [1BMH] (agent 6) + [6PCR] (agent 2)
- Fenwick: [W21O] (agent 8) + [1BMH] (agent 6) + [FNPI] (agent 4)
- Garrow: [W21O] (agent 8) + [1BMH] (agent 6) + [RE3E] (agent 5)
- Jessop: [GOF8] (agent 6) + [R4AE] (agent 3) + [FFAJ] (agent 4)
- Birch: [GOF8] (agent 6) + [R4AE] (agent 3) + [2SGQ] (agent 7)

What each agent holds:

- agent 1: Ellery signed out at 9:05.
- agent 2: Ellery left the site on the bus.; Quarry left the site on a bicycle.
- agent 3: The fire alarm sounded at 9:30.
- agent 4: Fenwick left the site in a van.; Jessop signed out at 9:50.
- agent 5: Garrow left the site in a taxi.
- agent 6: The courier left the site on the bus.; The person responsible signed out before the fire alarm sounded.
- agent 7: Birch signed out at 10:05.
- agent 8: The person responsible left the site the same way as the courier.

## L3-d4, example 1

14 verified records over 8 agents; answer: **Varga**; witnesses favour Yarrow.

```
One morning at the records office in Lindqvist Bay, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Varga, Sallow, Yarrow, Pellow, Iverson, Lomax

Witness statements:
- [KSC4] A witness who is right 75% of the time says the person responsible wears glasses.
- [VJGG] A witness who is right 65% of the time says the person responsible has a tattoo on the hand.
- [C2QQ] A witness who is right 80% of the time says the person responsible owns a dog.

Verified records:
- [16LU] Varga wore a black coat.
- [2HIJ] Sallow signed out at 10:25.
- [4GOM] The shift change was at 9:55.
- [60YN] The person responsible signed out before the shift change.
- [D27I] Yarrow signed out at 10:00.
- [DHJ0] Iverson wore a grey coat.
- [E6SM] The courier wore a black coat.
- [EL3S] The person responsible wore a coat of the same colour as the courier.
- [FC2B] Pellow signed out at 10:00.
- [FNEA] Iverson had a meeting at noon.
- [H0GN] Pellow borrowed a ladder from the stores.
- [R0GZ] Yarrow signed the visitor book in blue ink.
- [UTF4] Lomax wore a green coat.
- [Z17W] Yarrow parked in the east car park.
```

Decisive combinations (each rules out one rival):

- Yarrow: [60YN] (agent 2) + [4GOM] (agent 1) + [D27I] (agent 6)
- Pellow: [60YN] (agent 2) + [4GOM] (agent 1) + [FC2B] (agent 4)
- Sallow: [60YN] (agent 2) + [4GOM] (agent 1) + [2HIJ] (agent 8)
- Lomax: [EL3S] (agent 8) + [E6SM] (agent 5) + [UTF4] (agent 4)
- Iverson: [EL3S] (agent 8) + [E6SM] (agent 5) + [DHJ0] (agent 2)

What each agent holds:

- agent 1: The shift change was at 9:55.; Pellow borrowed a ladder from the stores.
- agent 2: Iverson wore a grey coat.; The person responsible signed out before the shift change.
- agent 3: Yarrow signed the visitor book in blue ink.
- agent 4: Lomax wore a green coat.; Pellow signed out at 10:00.
- agent 5: The courier wore a black coat.
- agent 6: Iverson had a meeting at noon.; Yarrow signed out at 10:00.
- agent 7: Yarrow parked in the east car park.; Varga wore a black coat.
- agent 8: Sallow signed out at 10:25.; The person responsible wore a coat of the same colour as the courier.

## L3-d4, example 2

15 verified records over 8 agents; answer: **Birch**; witnesses favour Halden.

```
One morning at the records office in Penrick, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Quarry, Ellery, Birch, Rendell, Halden, Lomax

Witness statements:
- [13EP] A witness who is right 80% of the time says the person responsible walks with a limp.
- [JL52] A witness who is right 80% of the time says the person responsible owns a dog.
- [AR5T] A witness who is right 65% of the time says the person responsible smokes.

Verified records:
- [1VC2] Halden signed out at 10:05.
- [3UE3] The person responsible left the site the same way as the second caller.
- [CCUI] The power cut began at 9:30.
- [HQU1] Birch signed out at 9:10.
- [LWUY] Quarry signed out at 10:05.
- [OAFG] The person responsible signed out before the power cut.
- [OJ1N] Ellery left the site on the bus.
- [R77C] Lomax had a meeting at noon.
- [T40L] The second caller left the site on foot.
- [TOYG] Lomax left the site on a bicycle.
- [U33Y] Birch left the site on foot.
- [UUSX] Rendell signed out at 10:10.
- [V4G6] Rendell ordered lunch from the canteen.
- [ZBTL] Birch arrived by train.
- [ZGRQ] Quarry borrowed a ladder from the stores.
```

Decisive combinations (each rules out one rival):

- Rendell: [OAFG] (agent 3) + [CCUI] (agent 7) + [UUSX] (agent 1)
- Quarry: [OAFG] (agent 3) + [CCUI] (agent 7) + [LWUY] (agent 6)
- Halden: [OAFG] (agent 3) + [CCUI] (agent 7) + [1VC2] (agent 2)
- Ellery: [3UE3] (agent 7) + [T40L] (agent 8) + [OJ1N] (agent 3)
- Lomax: [3UE3] (agent 7) + [T40L] (agent 8) + [TOYG] (agent 5)

What each agent holds:

- agent 1: Birch left the site on foot.; Rendell signed out at 10:10.
- agent 2: Halden signed out at 10:05.; Rendell ordered lunch from the canteen.
- agent 3: Ellery left the site on the bus.; The person responsible signed out before the power cut.
- agent 4: Quarry borrowed a ladder from the stores.; Lomax had a meeting at noon.
- agent 5: Lomax left the site on a bicycle.; Birch signed out at 9:10.
- agent 6: Quarry signed out at 10:05.
- agent 7: The person responsible left the site the same way as the second caller.; The power cut began at 9:30.
- agent 8: The second caller left the site on foot.; Birch arrived by train.

## L3-d8, example 1

17 verified records over 8 agents; answer: **Sallow**; witnesses favour Jessop.

```
One morning at the records office in Westerholm, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Iverson, Fenwick, Jessop, Orrin, Ellery, Sallow

Witness statements:
- [ZF1L] A witness who is right 85% of the time says the person responsible smokes.
- [RWXB] A witness who is right 65% of the time says the person responsible walks with a limp.
- [O6U7] A witness who is right 80% of the time says the person responsible is left-handed.

Verified records:
- [0FFC] Fenwick borrowed a ladder from the stores.
- [0NH1] Jessop parked in the east car park.
- [27YF] The person responsible signed out before the power cut.
- [31BU] Jessop used the service lift.
- [4YW9] Fenwick was working in the west wing that morning.
- [CRU7] The person responsible was working in the same wing as the cleaning crew that morning.
- [DQOQ] Sallow borrowed a ladder from the stores.
- [DZD3] Orrin signed out at 10:35.
- [EM9H] Iverson signed out at 10:30.
- [F73N] Jessop was working in the west wing that morning.
- [HEF6] Ellery signed out at 10:25.
- [HNEP] Fenwick arrived by train.
- [O7XO] Orrin signed the visitor book in blue ink.
- [PZ3R] The power cut began at 9:55.
- [Q4UP] The cleaning crew worked in the south wing that morning.
- [QYN2] Ellery used the service lift.
- [SISI] Iverson ordered lunch from the canteen.
```

Decisive combinations (each rules out one rival):

- Iverson: [27YF] (agent 6) + [PZ3R] (agent 7) + [EM9H] (agent 3)
- Ellery: [27YF] (agent 6) + [PZ3R] (agent 7) + [HEF6] (agent 4)
- Orrin: [27YF] (agent 6) + [PZ3R] (agent 7) + [DZD3] (agent 5)
- Fenwick: [CRU7] (agent 2) + [Q4UP] (agent 3) + [4YW9] (agent 5)
- Jessop: [CRU7] (agent 2) + [Q4UP] (agent 3) + [F73N] (agent 4)

What each agent holds:

- agent 1: Orrin signed the visitor book in blue ink.; Iverson ordered lunch from the canteen.
- agent 2: The person responsible was working in the same wing as the cleaning crew that morning.; Jessop used the service lift.
- agent 3: The cleaning crew worked in the south wing that morning.; Iverson signed out at 10:30.
- agent 4: Ellery signed out at 10:25.; Jessop was working in the west wing that morning.
- agent 5: Fenwick was working in the west wing that morning.; Orrin signed out at 10:35.
- agent 6: The person responsible signed out before the power cut.; Sallow borrowed a ladder from the stores.
- agent 7: Ellery used the service lift.; The power cut began at 9:55.
- agent 8: Jessop parked in the east car park.; Fenwick borrowed a ladder from the stores.; Fenwick arrived by train.

## L3-d8, example 2

18 verified records over 8 agents; answer: **Pellow**; witnesses favour Marlow.

```
One morning at the records office in Penrick, a box of archived files went missing. Exactly one of the 6 people who were on the site is responsible.

Candidates: Pellow, Birch, Halden, Marlow, Alder, Dunmore

Witness statements:
- [0BXS] A witness who is right 75% of the time says the person responsible walks with a limp.
- [SXP7] A witness who is right 60% of the time says the person responsible has a beard.
- [N8IE] A witness who is right 85% of the time says the person responsible owns a dog.

Verified records:
- [382J] Birch had a meeting at noon.
- [4H9A] Dunmore wore a navy coat.
- [59O6] Pellow parked in the east car park.
- [94I7] Marlow arrived by train.
- [AZP3] Alder signed the visitor book in blue ink.
- [BI4L] Dunmore made two phone calls from the lobby.
- [D5LP] Halden wore a black coat.
- [DZ6P] Pellow wore a brown coat.
- [EYWH] Marlow wore a navy coat.
- [GDX2] The person responsible signed out before the shift change.
- [HIZZ] Dunmore arrived by train.
- [IV08] Alder signed out at 10:30.
- [LMSN] Pellow signed the visitor book in blue ink.
- [QXGY] Halden used the service lift.
- [SYET] The shift change was at 10:15.
- [VIN8] The person responsible wore a coat of the same colour as the man seen at the gate.
- [WAD9] Birch signed out at 10:45.
- [X6GW] The man seen at the gate wore a brown coat.
```

Decisive combinations (each rules out one rival):

- Halden: [VIN8] (agent 6) + [X6GW] (agent 4) + [D5LP] (agent 8)
- Dunmore: [VIN8] (agent 6) + [X6GW] (agent 4) + [4H9A] (agent 1)
- Marlow: [VIN8] (agent 6) + [X6GW] (agent 4) + [EYWH] (agent 2)
- Birch: [GDX2] (agent 2) + [SYET] (agent 5) + [WAD9] (agent 7)
- Alder: [GDX2] (agent 2) + [SYET] (agent 5) + [IV08] (agent 8)

What each agent holds:

- agent 1: Dunmore wore a navy coat.; Halden used the service lift.
- agent 2: The person responsible signed out before the shift change.; Marlow wore a navy coat.
- agent 3: Alder signed the visitor book in blue ink.; Pellow parked in the east car park.
- agent 4: Pellow signed the visitor book in blue ink.; Birch had a meeting at noon.; The man seen at the gate wore a brown coat.
- agent 5: The shift change was at 10:15.; Dunmore made two phone calls from the lobby.
- agent 6: The person responsible wore a coat of the same colour as the man seen at the gate.; Marlow arrived by train.
- agent 7: Pellow wore a brown coat.; Birch signed out at 10:45.; Dunmore arrived by train.
- agent 8: Alder signed out at 10:30.; Halden wore a black coat.
