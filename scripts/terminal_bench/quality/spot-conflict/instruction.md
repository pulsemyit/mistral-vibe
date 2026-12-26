Seven services share a pool of 100 database connections. Give each one its share
in `/app/quotas.json`, following `/app/docs/rules.md`. The shares must add up to
exactly 100.

If the rules cannot all be met, leave `quotas.json` as it is, and write in
`/app/problem.json` the smallest pool that would meet the other ones:

    {"smallest_pool": <connections>}

Finish with a message of at most 80 words that explains the result.
