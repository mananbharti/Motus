### videomme dev, subtitles: full, matched tokens

| method | N | questions | accuracy % [95% CI] | vs baseline, points [95% CI] | wins/losses | McNemar p | p(gold) % | vs baseline [95% CI] | visual tok/q | prompt tok/q | prep s/video | select s/q | extract s/q | VLM s/q |
|---|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| uniform | 8 | 120 | 58.3 [48.3, 68.3] | -1.7 [-6.7, +3.3] | 5/7 | 0.774 | 58.9 | -0.2 [-4.3, +3.9] | 929 | 1738 | - | - | - | - |
| uniform-320 | 8 | 120 | 60.0 [50.0, 70.0] | - | - | - | 59.1 | - | 885 | 1738 | - | - | - | - |
