# Model and decision records — November 2026

1. **Keep a cheap baseline.** Intent-name overlap establishes a reproducible low-cost reference. It is weaker than a
   trained lexical baseline or modern encoder; no state-of-the-art claim is made.
2. **Separate fit, policy selection and evaluation.** Vocabulary/model fitting uses 7,993 training rows; 1,999 validation
   rows select the threshold; all 3,080 official test rows report the result. Four normalized training duplicates and
   seven overlaps with test utterances are removed before fitting.
3. **Evaluate abstention.** The validation-selected threshold is 0.20. It is a model score, not 20% calibrated confidence.
   On test it accepts 2,798 queries, of which 223 are wrong. Precision is 92.03%, and 282 queries require review.
4. **Retain failure evidence.** A handwritten instruction-like string is incorrectly treated as a confident routing
   candidate. A valid account-closure request also receives a confident label. Neither should trigger an account action.
   A real out-of-domain evaluation set and a domain review remain open work.
5. **Reject autonomous handling.** Current evidence supports a shadow pilot with human review only. It does not support
   automatic replies, actions or measured operational savings.

The threshold search uses a Wilson lower-bound heuristic on validation. Because the threshold is selected adaptively,
that validation bound is not a statistical guarantee. Independent test estimates and raw predictions remain available.
