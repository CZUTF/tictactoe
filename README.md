# UR Piškvorky 3×3 (Universal Robots CB3 + Intel RealSense D435i)

Webová aplikace pro ukázku dětem: robotická ruka Universal Robots CB3 (URSoftware `3.15.8`) osazená kamerou **Intel RealSense D435i** a **odpruženým držákem fixy** hraje 3×3 piškvorky proti dětem na volně položeném papíře A5 (`podklady/piskvorky_3x3_A5_landscape_aruco.svg`).

## 1. Příprava hardwaru a sítě

1. **Robot UR (CB3):**
   - Připojte Ethernet kabelem k PC a nastavte na síťové kartě Windows pevnou IP ze stejné podsítě, např. `192.168.10.10`, maska `255.255.255.0` (robot má IP `192.168.10.3`).
   - Na teach pendantu zapněte robota do režimu **Remote Control / Running** (nebo lokální chod bez spuštěného programu, porty `29999`, `30002`, `30004` musí být dostupné).
2. **Kamera Intel RealSense D435i:**
   - Připojte kvalitním **USB 3.0** kabelem k PC (modrý port).
3. **Hrací deska:**
   - Vytiskněte [piskvorky_3x3_A5_landscape_aruco.svg](podklady/piskvorky_3x3_A5_landscape_aruco.svg) v měřítku **100 %** (bez přizpůsobení okrajům, rozměr `210 × 148 mm`, A5 na šířku).

## 2. Spuštění aplikace

Spusťte `run.bat` (nebo z příkazové řádky):

```bat
.venv\Scripts\uvicorn.exe backend.app:app --host 0.0.0.0 --port 8000
```

Otevřete v prohlížeči **http://localhost:8000**.

## 3. První kalibrace (jednorázově pro stůl a držák)

Otevřete záložku **Kalibrace a nastavení**:

1. **Připojení hardwaru:** Zkontrolujte IP `192.168.10.3`, vypněte případné simulátory a klikněte na **Připojit / Použít**.
2. **Krok A — Pohledová pozice:** Pomocí tlačítka Freedrive na teach pendantu nastavte rameno **38–55 cm nad stůl** tak, aby kamera v živém náhledu viděla celý papír A5 se všemi 4 rohovými markery (`4/4 markery`). Klikněte na **Uložit pohledovou pozici a hloubku**.
3. **Krok B — Dotek 4 rohových markerů (ID 0–3):**
   - Nastavte fixu svisle nad střed markeru **ID 0 (TL)**, sjeďte k papíru tak, aby se pružinka lehce opřela (cca 1–2 mm zdvihu), a klikněte na **Uložit dotek ID 0 (TL)**.
   - Nechte zaškrtnuté **Zamknout orientaci (ID 0)** a pomocí tlačítek **Jog (`X±`, `Y±`, `Z±`)** se přesuňte postupně na středy **ID 1 (TR)**, **ID 2 (BR)** a **ID 3 (BL)** a uložte je.
   - Zkontrolujte výslednou chybu rozměrů (ideálně `< 2 mm`) a rovinnost stolu (`< 1,5 mm`).
4. **Krok C — Suchý test:** Klikněte na **Suchý test (15 mm nad papírem)**. Robot bezpečně obletí všechny 4 markery a střed `B2` ve výšce `15 mm` nad stolem. Teprve až budete s polohou spokojeni, vyzkoušejte hru s kreslením a případně dolaďte posuvník **Přítlak fixy Z [mm]**.

## 4. Průběh ukázky pro děti

1. Položte čistý papír A5 kamkoliv do zorného pole kamery a klikněte na **Nová hra**.
2. Dítě vždy začíná a může libovolnou fixou nakreslit **X** nebo **O** — kamera po vytažení ruky rozpozná tvar prvního tahu a robot si automaticky vezme opačný symbol.
3. V průběhu partie hraje robot automaticky (hloubková pojistka D435i hlídá, aby nad stolem nebyla ruka).
4. Na konci hry (remíza nebo výhra robotu se škrtnutím výherní trojice) vyměňte papír a klikněte na **Nová hra**.
5. Pro případ potřeby je vpravo nahoře vždy dostupné červené tlačítko **STOP**.
