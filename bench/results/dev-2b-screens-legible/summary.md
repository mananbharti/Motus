### screens dev, subtitles: none, matched frames

| method | N | questions | accuracy % [95% CI] | vs baseline, points [95% CI] | wins/losses | McNemar p | p(gold) % | vs baseline [95% CI] | visual tok/q | prompt tok/q | prep s/video | select s/q | extract s/q | VLM s/q |
|---|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| oracle | 4 | 72 | 97.2 [93.1, 100.0] | - | - | - | 97.1 | - | 456 | 545 | - | - | - | - |
| oracle-224 | 4 | 72 | 73.6 [59.7, 87.5] | -23.6 [-37.5, -11.1] | 0/17 | 0.000 | 72.5 | -24.5 [-38.0, -11.9] | 120 | 209 | - | - | - | - |
| oracle-320 | 4 | 72 | 91.7 [83.3, 98.6] | -5.6 [-13.9, +1.4] | 1/5 | 0.219 | 88.5 | -8.6 [-17.4, -1.2] | 248 | 337 | - | - | - | - |
| oracle-640 | 4 | 72 | 98.6 [95.8, 100.0] | +1.4 [-2.8, +5.6] | 2/1 | 1.000 | 98.2 | +1.2 [-2.2, +5.1] | 888 | 977 | - | - | - | - |
| oracle-896 | 4 | 72 | 98.6 [95.8, 100.0] | +1.4 [-2.8, +5.6] | 2/1 | 1.000 | 98.7 | +1.7 [-2.1, +6.0] | 1800 | 1889 | - | - | - | - |

Could the methods all be the same?

- N = 4 (none, frames): 5 methods from 73.6 to 98.6% on 72 questions. Methods that are all the same spread this far or further 0% of the time.
