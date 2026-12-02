"""Learning swarms: Model A (the game), Model B (the LLM protocol), estimation and validation.

Implements the specification "Learning Swarms" section by section:
    problems.py   section 1 and 6.2   hidden-profile problems, H1-H3 checks
    model.py      sections 2-5        beliefs (Lemma 1), utility, logit choice, Dirichlet report
    swarm.py      sections 5.1, 6     the swarm engine shared by Model A and Model B (records, views)
    protocol.py   section 6           prompts, structured replies, citation enforcement, LLM and dry-run agents
    planted.py    section 8.1-8.3     Stage 0, 1 and 2 trial designs
    fit.py        section 8.4         exact likelihood, MLE, bootstrap, test of R, functional-form checks
    benchmark.py  section 3.7         the ideal testimony weight beta_T*
    validate.py   section 9           registration, simulation of cells, rivals, decision rules
"""
