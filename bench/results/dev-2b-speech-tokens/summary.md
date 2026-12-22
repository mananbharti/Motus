### videomme dev, subtitles: budgeted, matched tokens

| method | N | questions | accuracy % [95% CI] | vs baseline, points [95% CI] | wins/losses | McNemar p | p(gold) % | vs baseline [95% CI] | visual tok/q | prompt tok/q | prep s/video | select s/q | extract s/q | VLM s/q |
|---|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| scout-320 | 8 | 120 | 53.3 [45.0, 62.5] | - | - | - | 53.2 | - | 753 | 1010 | - | - | - | - |
| scout-320+context | 8 | 120 | 56.7 [47.5, 66.7] | - | - | - | 57.1 | - | 729 | 1019 | - | - | - | - |
| scout-320+said | 8 | 120 | 50.8 [40.8, 60.8] | - | - | - | 52.5 | - | 596 | 1008 | - | - | - | - |
| scout-320+speech | 8 | 120 | 53.3 [43.3, 63.3] | - | - | - | 53.8 | - | 636 | 1013 | - | - | - | - |
| scout-320+woven | 8 | 120 | 56.7 [47.5, 65.8] | - | - | - | 55.3 | - | 586 | 1012 | - | - | - | - |
| uniform-320+context | 8 | 120 | 59.2 [48.3, 69.2] | - | - | - | 57.3 | - | 730 | 1009 | - | - | - | - |
| uniform-320+said | 8 | 120 | 53.3 [44.1, 63.3] | - | - | - | 54.1 | - | 592 | 998 | - | - | - | - |
| uniform-320+woven | 8 | 120 | 55.8 [45.8, 65.8] | - | - | - | 55.6 | - | 588 | 1007 | - | - | - | - |
| scout-320 | 16 | 120 | 57.5 [47.5, 67.5] | - | - | - | 56.3 | - | 1570 | 1998 | - | - | - | - |
| scout-320+context | 16 | 120 | 63.3 [54.2, 72.5] | - | - | - | 60.8 | - | 1576 | 2015 | - | - | - | - |
| scout-320+said | 16 | 120 | 60.8 [51.7, 70.0] | - | - | - | 57.5 | - | 1284 | 1982 | - | - | - | - |
| scout-320+speech | 16 | 120 | 61.7 [51.7, 71.7] | - | - | - | 58.8 | - | 1375 | 2003 | - | - | - | - |
| scout-320+woven | 16 | 120 | 60.8 [51.7, 70.0] | - | - | - | 57.3 | - | 1279 | 1987 | - | - | - | - |
| uniform-320+context | 16 | 120 | 62.5 [53.3, 71.7] | - | - | - | 59.6 | - | 1578 | 2002 | - | - | - | - |
| uniform-320+said | 16 | 120 | 63.3 [53.3, 72.5] | - | - | - | 59.9 | - | 1283 | 1977 | - | - | - | - |
| uniform-320+woven | 16 | 120 | 62.5 [53.3, 71.7] | - | - | - | 59.5 | - | 1284 | 1986 | - | - | - | - |

Could the methods all be the same?

- N = 8 (budgeted, tokens): 8 methods from 50.8 to 59.2% on 120 questions. Methods that are all the same spread this far or further 20% of the time.
- N = 16 (budgeted, tokens): 8 methods from 57.5 to 63.3% on 120 questions. Methods that are all the same spread this far or further 63% of the time.
