# Čūska, kas mācās — Odrija M.

Q-learning aģents, kas apgūst darbības no spēles atalgojuma. Aģents neizmanto BFS, A* vai ar roku rakstītu ceļu/ābola stratēģiju; izvēli nosaka Q tabula.

## Palaišana

No repozitorija saknes:

```powershell
python snake\odrija_m\live.py
```

Logs sāk animētu treniņu automātiski. **Pauze/Turpināt** aptur vai atsāk mācīšanos, karšu izvēlne pārslēdz karti, bet ātruma izvēlne ļauj redzēt katru gājienu vai ātri apmācīt līdz 1200 spēlēm. Paātrinātajā režīmā čūska pārvietojas pa vairākiem gājieniem starp ekrāna atjauninājumiem. Aizverot logu, Q tabula tiek saglabāta.

Pilnie eksperimenti un vizuālā atskaite:

```powershell
python snake\odrija_m\train.py
python snake\odrija_m\report.py
```

`train.py` pēc apmācības saglabā `q_table.json` un izveido `report\report.html`. Testi:

```powershell
python -m unittest discover -s snake\odrija_m -p "test_*.py"
```

Turnīra aģents ir `agent.py`; importējot to, treniņš nesākas un tabula tiek ielādēta no blakus esošā `q_table.json`.

## Aģenta stāvoklis

- **Bāze** — 11 `basic_features` pazīmes, ko nodrošina nemaināmā `snake_env.py`.
- **Relatīvais** — lokālās briesmas, ābola virziens attiecībā pret čūskas galvu un aptuvens attālums.
- **Paplašinātais** — relatīvās pazīmes un attālums līdz šķērslim katrā no trim iespējamajiem virzieniem. Attālums tiek lietots tikai kā stāvokļa pazīme, nevis lai izrēķinātu ceļu.

Q tabula glabā katras stāvokļa atslēgas trīs darbību vērtības: taisni, pa labi un pa kreisi. `agent.py` vienmēr izvēlas darbību ar lielāko iemācīto Q vērtību.

## Eksperimenti

`train.py` vispirms izmēra nejaušo aģentu, tad apmāca bāzi un salīdzina atsevišķus uzlabojumus: ε samazināšanu, relatīvās pazīmes, lokālo šķēršļu attālumu, treniņu vairākās kartēs un α/γ maiņu. Validācijas sēklas ir nodalītas no turnīra sēklām; paša karte netiek izmantota apmācībā. Pilnā tabula un learning curve ir [vizuālajā atskaitē](report/report.html).

| ID | Izmaiņa | Treniņa spēles | Validācija (āboli/spēlē) | Turnīra vidējais (āboli/spēlē) |
|---|---|---:|---:|---:|
| R | Nejaušais aģents | — | — | 0,02 |
| E1 | Bāze: `basic_features`, karte_1, ε = 0,1 | 3000 | 16,27 | **16,58** |
| E2 | ε samazināšana | 3000 | 10,33 | 8,32 |
| E3 | Relatīvas ābola pazīmes | 3000 | 12,00 | 8,93 |
| E4 | Lokāls attālums līdz šķērslim | 3000 | 5,73 | 6,38 |
| E5 | Paplašinātās pazīmes, treniņš kartēs 1–3 | 3000 | 8,13 | 8,88 |
| E6 | α = 0,05, γ = 0,95 | 3000 | 9,27 | 8,63 |
| E7 | Bāzes pazīmes, ilgāks treniņš kartēs 1–3 | 9000 | **19,00** | 16,48 |

Turnīra vidējais ir vienādi svērts rezultāts kartēs 1–3, katrā izmantojot sēklas 42–61. E7 ieguva labāko validāciju un pārspēja E1 kartēs ar sienām (karte_2: 17,05 pret 16,45; karte_3: 11,15 pret 10,10), tomēr E1 bija nedaudz labāks kopējā turnīra vidējā (16,58 pret 16,48), tāpēc `q_table.json` izvēlēta E1 tabula. Nejaušais aģents ieguva vidēji tikai 0,02 ābolus.

Treniņā izmantoti vides sēklu numuri no 1000 uz augšu; Q-learning izvēļu nejaušais ģenerators sākas ar `seed=42`. Turnīra novērtējums izmanto sēklas 42–61, savukārt pārnese uz `karte.txt` tiek mērīta bez treniņa šajā kartē.

## Aizstāvēšanai — īsās atbildes

1. **Q atjaunošana:** `Q(s,a) ← Q(s,a) + α·(r + γ·max Q(s',a') − Q(s,a))`. `Q(s,a)` ir vecais novērtējums, `α` nosaka, cik daudz jauno pieredzi ņem vērā, `r` ir tūlītējais atalgojums, `γ` sver nākotnes ieguvumu, bet `max Q(s',a')` ir labākā nākamā darbība. Beigu stāvoklī nākotnes daļa ir nulle.
2. **ε = 0:** aģents nekad neizpēta un var iestrēgt sliktā izvēlē. **ε = 1:** tas vienmēr darbojas nejauši un neizmanto to, ko iemācījies.
3. **Sienas:** bāzes pazīmes redz tikai tūlītējas briesmas un ābola vispārīgo pusi; tās neatšķir, piemēram, “ābols aiz sienas” no “ābols brīvā ceļā”. Šķēršļu pazīmes un treniņš vairākās kartēs šo problēmu daļēji mazina.
4. **Kāpēc ne visa karte:** katrai šūnai būtu vairāki iespējamie stāvokļi, tāpēc kombināciju skaits aug eksponenciāli. Gandrīz katra situācija būtu jauna un Q tabulā nebūtu pietiekami daudz atkārtotas pieredzes.
5. **Q-learning pret BFS:** BFS katrā gājienā meklē ceļu pēc kartes un noteikumiem, neko nemācoties. Q-learning izvēlas no iepriekš saņemtām atalgojuma vērtībām; tas mācās ar mēģinājumiem un var kļūdīties.
