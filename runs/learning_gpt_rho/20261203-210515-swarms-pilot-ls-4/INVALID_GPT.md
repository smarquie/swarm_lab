# GPT replies failed in this run (found 4 Dec 2026)

Every GPT call returned `401 - Your API key has expired`; the runner filled each GPT message with a placeholder
(parse status `['error:AuthenticationError', 'filled']`): a fixed answer and no clue. GPT agents therefore took no
real part in any swarm of this run.

- validation3 run 20261203-184601: all 5,465 GPT messages filled, in all 240 swarms -> the run is INVALID for the
  validation of gptline-rho (every swarm has GPT agents). The official validation was not completed.
- pilot run 20261203-210515: K16-mixed (20 swarms, 4 GPT agents each) INVALID; K16-qwen16 and D8-qwen16 contain no
  GPT agent and are VALID. check16-gptline-rho.json in the pilot folder covers all three cells; its K16-mixed row,
  R1 and Brier include the invalid cell and must not be used.

Both runs stay on disk unchanged. The registration stands (design unchanged); the invalid parts are to be rerun with a
renewed GPT key, in new run folders.
