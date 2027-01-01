# AZ-Eval v2.2: smoke-test sample audit (20 items, 2026-12-27)

File sha256 `231d1913…68cdc`. Items selected with seed 0, stratified by category.

| Item | Finding | Effect on scoring |
|---|---|---|
| az-967 | "Rəşad Sadıqov" refers to two Azerbaijani footballers (born 1982 and 1983). Only 1982 is accepted. | A correct answer of 1983 is marked wrong. **Ambiguous item.** |
| az-935 | A birthplace question is filed under `mathematics`. Its accepted list has non-words made by suffixing an already inflected form ("Bakıdada", "Bakıdaya"). | Category analyses are polluted; extra non-words are accepted. |
| az-1192 | "15-ci il" ("15th year") is accepted as the atomic number of phosphorus. | Lenient, harmless here. |
| many EN | Aliases like "the In 1982" and "the In Baku". | Generator artifacts, harmless. |
| az-810, az-823 | Calendar (12/24 Oct 1813) and two-term (1969/1993) ambiguity. | Handled: both answers are accepted. |
| az-1066 | Gold "Ömər Eldarov" confirmed by two sculptor catalogues (soviet-art.ru, qgallery.net). | OK |
| 14 others | Checked by hand (capitals, atomic numbers, arithmetic, currency, languages, works). | OK |

**Conclusion:** 1 of 20 items is ambiguous and 1 is miscategorised. The alias generator is sloppy and errs on the lenient side.
Before use: a larger random audit, excluding ambiguous items, and our own category check.
