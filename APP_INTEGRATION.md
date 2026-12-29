# MindSight — App ↔ PC integration (what the app needs to do)

This explains what your app code must do to talk to the MindSight stress-evaluation
service running on my PC, over WiFi. No cloud, no Firebase — the app sends a minute of
sensor readings straight to my PC and gets the stress report back in the same response.

You don't need any of my Python code. Everything you need is this one document.

---

## The flow

```
wearable  ──►  your app  ──►  my PC (HTTP server)  ──►  report back to your app
              (collects        (evaluates the minute,     (you show / store it)
               1 min of         returns stress result)
               readings)
```

One **batch = one minute** of readings = one stress report. So roughly once per minute
your app makes **one HTTP POST** and gets one JSON report back.

---

## Before anything: the network

- My PC and your phone **must be on the same WiFi network.** (The PC has a private LAN
  address that only works inside that network — this is normal, it's NAT.)
- You send requests to **my PC's address on the LAN**, e.g. `http://192.168.1.42:8000`.
  - I'll give you the exact IP when we test. It can change between sessions, so make it a
    **config value in your app**, not hardcoded.
  - Port is **`8000`**.
- Some WiFi networks (university / guest) block phone↔PC traffic ("client isolation"). If
  requests time out even though my server is up, that's the cause — we'll fall back to a
  phone hotspot or home router for the demo.

That's the whole networking side. It's plain HTTP over WiFi.

---

## What you send: `POST /batch`

This is the main one — call it once per completed minute.

- **Method:** `POST`
- **URL:** `http://<MY_PC_IP>:8000/batch`
- **Header:** `Content-Type: application/json`
- **Body:** JSON in exactly this shape:

```json
{
  "user_id": "user-001",
  "batch_id": "2026-06-27_14-30-00",
  "readings": [
    { "ts": 1782923400000, "bpm": 72.0, "eda": 2.85 },
    { "ts": 1782923401000, "bpm": 73.0, "eda": 2.91 },
    { "ts": 1782923402000, "bpm": 71.0, "eda": 2.78 }
  ]
}
```

### Field rules (read carefully — the server validates these)

| Field | Type | Rule |
|---|---|---|
| `user_id` | string | Use **the same id you use for this person in Firebase**. The identity is the *person*, not the road — sending the same `user_id` over both transports keeps their reports tied together. |
| `batch_id` | string | **Must be `"YYYY-MM-DD_HH-MM-SS"`** (the start time of the minute). This is not cosmetic — the date is how daily/weekly summaries find this minute later. |
| `readings` | array | The minute's samples. Send a **full minute** (~60). Too few → the server replies `"evaluated": false` (see below). |
| `readings[].ts` | number | Unix timestamp in **milliseconds**. |
| `readings[].bpm` | number | Heart rate (beats per minute). |
| `readings[].eda` | number | **Skin conductance in microsiemens (µS)** — i.e. *already converted* on your side (as you currently do). Do **not** send the raw ADC value. |

> If a field is missing or the wrong type, the server rejects the request with HTTP **422**
> and a JSON message saying which field is wrong. Your code should treat 422 as "I sent a
> malformed batch" (a bug to fix), not as a normal retry.

---

## What you get back

**Success (HTTP 200):**

```json
{ "evaluated": true, "stress_probability": 0.34, "signal_quality": "good" }
```

- `stress_probability` — number `0.0`–`1.0`. Higher = more stress. This is the value to show/store.
- `signal_quality` — `"good"` or `"poor"`. `"poor"` means the readings were noisy; you may
  want to flag or de-emphasize that minute.

**Minute too short / unusable (still HTTP 200):**

```json
{ "evaluated": false, "stress_probability": null, "signal_quality": null }
```

- Means the server couldn't make a reliable evaluation (usually too few readings). Don't
  show a stress value for this minute. Not an error — no need to retry the same data.

So your handling is just: **check `evaluated`** → if `true`, use the two numbers; if `false`,
skip that minute.

---

## Reliability — important (this is your responsibility)

With Firebase, the cloud buffered data if the receiver was offline. Direct HTTP does not, so
**the app must handle delivery itself:**

- If a POST **fails** (PC asleep, off WiFi, timeout) → **keep the batch in a local queue and
  retry later.** Don't drop it.
- A **200 response is your "delivered" confirmation.** Only then can you consider that minute
  sent.
- Recommended: a small on-device queue of unsent batches, flushed when the PC is reachable
  again. Use a sane timeout (e.g. 5–10 s) so a sleeping PC doesn't freeze your UI.

---

## Optional endpoints (only if you want to show summaries)

You don't have to call these — the per-minute POST already returns each result. But if you
want daily/weekly views, the server computes them from the minutes it has stored:

```
GET http://<MY_PC_IP>:8000/reports/daily/<user_id>/<YYYY-MM-DD>
GET http://<MY_PC_IP>:8000/reports/weekly/<user_id>/<YYYY-MM-DD>   (the date = a Monday)
```

Daily returns something like:

```json
{
  "user_id": "user-001",
  "date": "2026-06-27",
  "minutes_evaluated": 119,
  "mean_stress_probability": 0.3556,
  "peak_stress_probability": 0.6697,
  "peak_batch": "2026-06-27_16-36-49",
  "poor_quality_minutes": 12,
  "poor_quality_fraction": 0.101,
  "hourly_breakdown": [ { "hour": "14", "minutes": 27, "mean_stress_probability": 0.3768 }, ... ]
}
```

And there's a reachability check you can ping before sending (e.g. to show a "connected" dot):

```
GET http://<MY_PC_IP>:8000/health   →   { "status": "ok" }
```

---

## Quick test you can run yourself

You can test against my server (once I give you the IP) with plain `curl`, no app needed —
just to confirm the contract before wiring it into the app:

```bash
# replace 192.168.1.42 with the IP I give you
curl -s http://192.168.1.42:8000/health

curl -s -X POST http://192.168.1.42:8000/batch \
  -H "Content-Type: application/json" \
  -d '{"user_id":"user-001","batch_id":"2026-06-27_14-30-00",
       "readings":[{"ts":1782923400000,"bpm":72,"eda":2.85}]}'
```

---

## Illustrative app-side code (adapt to your stack)

Pseudocode — the concept, not a specific language:

```javascript
async function sendMinute(batch) {            // batch = {user_id, batch_id, readings:[...]}
  try {
    const res = await fetch(`http://${PC_IP}:8000/batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(batch),
      // set a timeout so a sleeping PC doesn't hang the UI
    });

    if (res.status === 422) { logBug("malformed batch", await res.json()); return; }
    if (!res.ok)            { queueForRetry(batch); return; }   // network/server problem

    const report = await res.json();
    if (report.evaluated) {
      showStress(report.stress_probability, report.signal_quality);
    }
    // delivered OK — remove from local queue
  } catch (e) {
    queueForRetry(batch);   // PC unreachable / timeout → keep it, try again later
  }
}
```

---

## Summary — your checklist

- [ ] Collect ~1 minute of readings (`ts` ms, `bpm`, `eda` in µS) per batch.
- [ ] Build the JSON exactly as above; `batch_id` in `YYYY-MM-DD_HH-MM-SS`.
- [ ] `POST` it to `http://<MY_PC_IP>:8000/batch` over the shared WiFi.
- [ ] On 200: if `evaluated`, use `stress_probability` + `signal_quality`.
- [ ] On failure/timeout: queue and retry — don't lose the batch.
- [ ] Make the PC IP + port a config value, not hardcoded.
- [ ] (Optional) Use the daily/weekly/health GET endpoints for summaries and a connection indicator.

Anything unclear, ping me — but this is genuinely just "POST a JSON, read a JSON back." 🙂
