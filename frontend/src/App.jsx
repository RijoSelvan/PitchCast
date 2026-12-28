import React, { useEffect, useState } from "react";

export default function App() {
  const [venues, setVenues] = useState([]);
  const [selected, setSelected] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    fetch("/api/venues")
      .then((r) => r.json())
      .then((data) => {
        setVenues(data);
        if (data.length) setSelected(data[0].venue_id);
      });
  }, []);

  const runPredict = async () => {
    const res = await fetch("/api/predict/baseline", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        venue_id: selected,
        grass_cover_pct: 35,
        pitch_moisture_pct: 32,
        match_day: 1,
        innings: 1,
        overs_bowled: 5,
        ball_age_overs: 4,
      }),
    });
    setResult(await res.json());
  };

  return (
    <main style={{ fontFamily: "system-ui, sans-serif", maxWidth: 880, margin: "2rem auto", padding: "0 1rem" }}>
      <h1>PitchCast — React Frontend Scaffold (Phase 1 → Phase 2)</h1>
      <p>Connected to FastAPI backend via Vite proxy (<code>/api</code>).</p>
      <div style={{ display: "flex", gap: 12, marginBottom: 16 }}>
        <select value={selected} onChange={(e) => setSelected(e.target.value)}>
          {venues.map((v) => (
            <option key={v.venue_id} value={v.venue_id}>
              {v.name} ({v.soil_type})
            </option>
          ))}
        </select>
        <button onClick={runPredict}>Predict Baseline</button>
      </div>
      {result && (
        <pre style={{ background: "#0f172a", color: "#e2e8f0", padding: 16, borderRadius: 10 }}>
          {JSON.stringify(
            {
              venue: result.venue_name,
              swing: result.predicted_swing_index,
              bounce: result.predicted_bounce_index,
              rating: `${result.swing_rating} Swing / ${result.bounce_rating} Bounce`,
            },
            null,
            2
          )}
        </pre>
      )}
    </main>
  );
}
