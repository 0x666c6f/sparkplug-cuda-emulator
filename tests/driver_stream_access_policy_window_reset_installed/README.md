# Installed Driver stream access-policy window reset

GB10 gate 2120 captured all twelve rows in each default-stream mode. The caller sets and then resets an explicit stream's window. It checks the null base, zero size, +0.0 ratio, both cache properties, independent stream windows, return statuses and guards. Four substituted traces verify the comparison rejects an old window, failed reset, a changed third stream and a damaged guard.
