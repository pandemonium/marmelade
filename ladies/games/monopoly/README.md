# Svenskt text-Monopol

Ett lokalt spel för 2–4 spelare, helt skrivet i Marmelade. Spelet använder den
klassiska svenska Stockholmsplanen, från Västerlånggatan till Norrmalmstorg.

## Kör

Bygg och kör den verifierade native-binären:

```sh
./compile-lady.sh --backend native ladies/games/monopoly
./ladies/games/monopoly/exe
```

Programmet frågar efter 2–4 spelare. Spelare 1 är alltid en människa; för övriga
platser ger ett tomt namn en NPC, medan ett namn ger en lokal mänsklig spelare. Det går
alltså att spela ensam mot en, två eller tre NPC:er. Därefter är alla menyer
obuffrade: en tangent utför valet direkt, utan Enter. Tryck `h` för hjälp.
De viktigaste tangenterna är `r` för tärningarna, `k` för köp, `a` för auktion,
`m` för den paginerade lagfartsmenyn och `e` för att avsluta turen. Tryck `b` under
en auktion för att skriva ett valfritt belopp; själva beloppet är buffrat och avslutas
med Enter. Varje tur visar ett litet utsnitt av spelplanen runt den aktiva spelaren.
På en rak sida visas grannrutorna i spelplanens riktning; i ett hörn visas utsnittet
som ett L. Gatornas färgband vet vilken sida av planen de ligger på och vetter inåt,
precis som på den fysiska spelplanen. Stationer, verk, kort-, skatte- och hörnrutor har
egna skyltar. Tangenten `v` visar samma närområde separat.

En kompakt händelselogg flyter som en högerförankrad panel; dess högra ram följer
terminalens högerkant när terminalen ändrar storlek. Den visar de åtta senaste
handlingarna från både människor och NPC:er. Ett kortdrag loggas som hela kedjan:
tärningsslag, kortruta, kortets innebörd och den slutliga rutan eller effekten. Inget
kapas bara för att det är bredare än panelen. På en smal terminal kan den flytande
panelen därför lägga sig ovanpå spelplanen i stället för att flyttas under den.

Chans och Allmänning visas som färgade kort i en egen ruta. En människas kort ligger
kvar tills valfri tangent trycks; NPC:er lägger undan sina kort själva. NPC-handlingar
har en kort paus emellan så att slag, köp och turbyte går att följa på skärmen.
De båda kortlekarna blandas separat vid spelstart och representeras som skilda,
icke-tomma kötyper. Vanliga dragna kort läggs underst i sin lek. Ett frikort tas
däremot ur leken medan en spelare håller det och lämnas tillbaka till rätt lek när
det används eller återgår till banken.

## Struktur

- `Domain.lady` definierar spelets slutna domän: spelare, lagfarter, fängelsestatus,
  skulder och deras fortsättningar, auktioner, turfas, kort och kommandon. Skuld och
  auktion ligger i respektive turfas i stället för i parallella valfria fält. En gatas
  bebyggelse är en algebraisk datatyp för obebyggd gata, ett typat antal hus eller
  hotell; hotell är aldrig ett magiskt femte hus. Stationer och verk har en annan
  lagfartstyp och kan därför inte bära bebyggelse.
- `Domain/Board.lady` är den svenska spelplanen. Varje gata innehåller hela sitt
  lagfartskort: pris, huspris och alla sex hyresnivåer. Där ligger även Chans- och
  Allmänning-korten.
- `Domain/Board/Rules.lady` är den rena tillståndsövergången. `Rules.apply` tar ett
  kommando och ett spelvärde och lämnar nästa spelvärde; terminal-I/O förekommer inte
  i regellagret. Resultat, fel och kortidentiteter lagras som typade domänvärden,
  aldrig som färdigformulerade meddelanden. Samma övergång skapar typade loggposter
  med aktör, kommando, resultat, tärningar, start- och slutposition samt alla kort som
  drogs under övergången.
- `Presentation.lady` innehåller svenska `Display`-vittnen för spelresultat, kort,
  spelarnamn och spelplanens rutor.
- `Npc.lady` är en ren, typad beslutspolicy. NPC:erna producerar vanliga `Command`-
  värden och får aldrig ändra speltillståndet utanför `Rules.apply`.
- `Domain/Board/Rule_Tests.lady` innehåller rena regressioner för penningöverföringar,
  kortförvaring, fasernas nyttolaster, konkursauktioner och finansiering under auktion.
  De verifieras vid start innan terminalgränssnittet öppnas.
- `Root.lady` sköter endast det obuffrade tangentgränssnittet, menyerna och spellopen.

Regelmotorn omfattar bland annat obligatorisk auktion när ett köp avböjs, tre lika
slag till fängelse, fängelseförsök och frikort, dubblerad grundhyra för monopol,
stations- och verkshyra, jämnt byggande och försäljning, bankens begränsade antal
hus/hotell, belåning och lösen med ränta samt skuldhantering före konkurs.

Fri parkering ger medvetet ingen jackpot: det är en vanlig husregel, inte en del av
originalreglerna.
