# Product brief

## User and decision
A support operations lead wants to triage incoming requests while controlling wrong queues and review workload.
A product owner needs to choose an operating point instead of presenting model accuracy alone. These are hypotheses
based on the support task; no interviews or production deployment are claimed.

## Core workflow
Train/evaluate → inspect category errors → select a validation operating point → inspect individual suggestions and
feature contributions → retain human control. No message is sent and no financial/account action is taken.

## Success measures
Primary: precision among accepted routes. Trade-off: coverage and review burden. Diagnostics: macro F1, category-level
errors and out-of-domain behavior. Illustrative costs clarify the sensitivity to a wrong route but are not savings.
A high overall score is insufficient for a sensitive individual intent such as account closure.

## Scope choices
A local linear model makes the comparison reproducible without paid APIs, and sparse term contributions make failures
inspectable. An LLM was not needed to establish this baseline. Model generation, multilingual routing, production queues
and autonomous replies are outside the current scope.

## Next research and pilot
Have support specialists review a stratified error sample and estimate the actual cost of incorrect routing. Validate
against a consented in-domain dataset; shadow suggestions beside existing manual triage. Track overturned suggestions,
review time, escalation outcomes and subgroup/language performance where appropriate and lawful. No such pilot has run.
