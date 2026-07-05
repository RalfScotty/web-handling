# -*- coding: utf-8 -*-
"""
Registerregelung — Lern-Cockpit
================================
Interaktives Streamlit/Plotly-Cockpit zum Erlernen der Registersimulation und
-regelung. Modellbasis: das Notebook `registercontrol.ipynb`.

Maschine:  4 Druckwerke, 3 Spans  ->  3 geregelte Registerfehler e1, e2, e3.

Kern-Bausteine:
  * Strecke = INTEGRATOR + TOTZEIT + KASKADE (PDF Gl. 17 / Notebook simulate_pi_cascade):
        phi_k = Integral(u_k);   e_j = phi_{j+1}(t) - phi_j(t-tau) + kappa*e_{j-1}(t-tau),  tau = L/v
     -> Geschwindigkeitssprung => e RAMPT (Integrator);  e1 sofort, e2 nach tau, e3 nach 2tau (Totzeit).
  * ZEITDISKRETER, rapportgetakteter Regler + Entkoppler:  T_s = L_R / v  (drehzahlinvariant),
    Stellgroessen als Zero-Order-Hold (ZOH) gehalten.
  * Geometrie getrennt einstellbar:  Span L -> Totzeit tau = L/v ;  Druckwalzen-Durchmesser D ->
    Rapportlaenge L_R = pi*D -> Reglertakt T_s = L_R/v.  tau und T_s koennen unterschiedlich sein.
  * Reglertypen:  PI | Smith-PI (Totzeitkompensator) |
    Kalman-DOB (P-Regler, I-Anteil ersetzt durch Kalman-Stoerbeobachter: schaetzt d, steuert -d vor).
  * Entkoppler:  ohne | dynamisch (Washout) (totzeitrichtig, exakt).
  * Stoerung (Sprung/Impuls) auf eine Zone, optionales Prozessrauschen (Geschw.-Rauschen).
  * Hochlauf-Szenario:  Bahngeschwindigkeit rampt v_start -> v_end (einstellbar); Beschleunigungsstoerung
    d = k*dv/dt (Achs-Nachfuehrfehler); Vergleich PI vs Smith-PI vs Kalman-DOB (laengenbasiertes Modell).
  * Bahngeschwindigkeit v in m/min (Anzeige); intern m/s (v[m/s] = v[m/min]/60).
  * Feinsicht im Tab "Washout-Theorie": kappa ist das Zeitmittel des Hochpasses W(s)=tau_w*s/(tau_w*s+1).

Start:   streamlit run register_cockpit.py
"""
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ----------------------------------------------------------------------------------
#  Maschinen-Animation (SVG + JS, als HTML eingebettet)
# ----------------------------------------------------------------------------------
def machine_animation_html(v0, L_span, L_R, decoupler="washout", height=330):
    """Liefert eigenstaendiges HTML: 4 Druckwerke + Gegendruckzylinder, laufende Bahn,
    Druckmarken (1 je Rapport) und Sensoren. Bahngeschwindigkeit treibt die Animation.
    Werkabstand = Span L (240 px); Markenabstand = Rapport L_R = pi*D (skaliert relativ zum Span)."""
    v_px = max(20.0, v0 * 50.0)          # Bahngeschwindigkeit -> Pixel/s
    works = [140, 380, 620, 860]         # x-Positionen der 4 Werke (Spalten) = Span L (240 px Abstand)
    rap_px = 240.0 * (L_R / L_span)       # Rapportabstand in px = Walzenumfang relativ zum Span
    cmyk = ["#17a2b8", "#d63384", "#ffc107", "#212529"]  # 4 Werke (C, M, Y, K)
    tmpl = r"""<!doctype html><html><head><meta charset="utf-8"><style>
  html,body{margin:0;background:#0e1117;font-family:'Segoe UI',Arial,sans-serif;overflow:hidden;}
  text{fill:#cfd6e4;}
  .lbl{font-size:13px;font-weight:600;fill:#e6e9f0;}
  .sm{font-size:10px;fill:#9aa4b8;}
  .wk{font-size:12px;font-weight:600;}
</style></head><body>
<svg id="svg" viewBox="0 0 1000 330" width="100%" height="__H__" preserveAspectRatio="xMidYMid meet">
 <defs>
  <radialGradient id="cyl" cx="35%" cy="30%" r="75%">
   <stop offset="0%" stop-color="#7d8cab"/><stop offset="55%" stop-color="#41506b"/><stop offset="100%" stop-color="#222a3a"/>
  </radialGradient>
  <radialGradient id="cylc" cx="35%" cy="30%" r="75%">
   <stop offset="0%" stop-color="#9c7b54"/><stop offset="55%" stop-color="#664c32"/><stop offset="100%" stop-color="#3a2c1d"/>
  </radialGradient>
  <linearGradient id="webg" x1="0" y1="0" x2="0" y2="1">
   <stop offset="0%" stop-color="#f6f7f9"/><stop offset="100%" stop-color="#d4d9e1"/>
  </linearGradient>
 </defs>
 <rect x="0" y="0" width="1000" height="330" fill="#0e1117"/>
 <text x="12" y="22" class="lbl">4 Druckwerke &#183; 3 Spans &#8212; Bahn l&#228;uft &#8594;, Druckmarken &amp; Sensoren</text>
 <rect x="0" y="297" width="1000" height="5" fill="#2a3242"/>
 <rect x="0" y="161" width="1000" height="12" fill="url(#webg)"/>
 <g id="marks"></g>
 <g id="works"></g>
 <g id="sensors"></g>
 <text id="vlab" x="12" y="320" class="sm"></text>
 <text x="560" y="320" class="sm">&#9632; CMYK-Marke &#8212; jedes Werk druckt seine Farbe dazu  &#9679; Sensor blinkt beim Durchlauf</text>
</svg>
<script>
const NS="http://www.w3.org/2000/svg";
const V=__VPX__, RAP=__RAP__, R=40, WEBY=167, WORKS=__WORKS__, COL=__COL__;
function el(t,a){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);return e;}
const gM=document.getElementById("marks"),gW=document.getElementById("works"),gS=document.getElementById("sensors");
const spokes=[], sens=[], rings=[], flash=[0,0,0,0];
WORKS.forEach((x,i)=>{
  // Druckzylinder (oben) + Gegendruckzylinder (unten) bilden den Nip auf der Bahn
  gW.appendChild(el("circle",{cx:x,cy:WEBY-R,r:R,fill:"url(#cyl)",stroke:"#0c1018","stroke-width":2}));
  gW.appendChild(el("circle",{cx:x,cy:WEBY+R,r:R,fill:"url(#cylc)",stroke:"#0c1018","stroke-width":2}));
  // farbiger Ring = Druckfarbe des Werks (blitzt beim Markendruck)
  const ring=el("circle",{cx:x,cy:WEBY-R,r:R-6,fill:"none",stroke:COL[i],"stroke-width":3,opacity:0.85});
  gW.appendChild(ring); rings.push(ring);
  // Speichen zur Rotationsanzeige (oben + unten, gegenlaeufig)
  const su=el("g",{}), sl=el("g",{});
  for(let k=0;k<6;k++){const a=k*60*Math.PI/180;
    su.appendChild(el("line",{x1:x,y1:WEBY-R,x2:x+(R-7)*Math.cos(a),y2:(WEBY-R)+(R-7)*Math.sin(a),stroke:"#aebdd6","stroke-width":2,opacity:0.7}));
    sl.appendChild(el("line",{x1:x,y1:WEBY+R,x2:x+(R-7)*Math.cos(a),y2:(WEBY+R)+(R-7)*Math.sin(a),stroke:"#caa888","stroke-width":2,opacity:0.7}));}
  gW.appendChild(su);gW.appendChild(sl);spokes.push([su,sl]);
  gW.appendChild(el("circle",{cx:x,cy:WEBY-R,r:3,fill:"#0c1018"}));
  gW.appendChild(el("circle",{cx:x,cy:WEBY+R,r:3,fill:"#0c1018"}));
  const t=el("text",{x:x,y:WEBY-2*R-12,"text-anchor":"middle",class:"wk",fill:COL[i]});t.textContent="Werk "+(i+1);gW.appendChild(t);
  // Sensor knapp stromabwaerts des Nips, liest die Marke
  const sx=x+R+18, sy=WEBY-30;
  gS.appendChild(el("line",{x1:sx,y1:sy+10,x2:sx,y2:WEBY-2,stroke:"#ff6b6b","stroke-width":1.5,"stroke-dasharray":"3 3",opacity:0.5}));
  const box=el("rect",{x:sx-9,y:sy-9,width:18,height:18,rx:3,fill:"#1b2233",stroke:"#ff6b6b","stroke-width":1.5});
  const dot=el("circle",{cx:sx,cy:sy,r:4,fill:"#5a6275"});
  gS.appendChild(box);gS.appendChild(dot);
  const lt=el("text",{x:sx,y:sy-13,"text-anchor":"middle",class:"sm"});lt.textContent="Sensor";gS.appendChild(lt);
  sens.push({x:sx,dot:dot,box:box});
});
// Gegendruck-Beschriftung (einmal)
const gt=el("text",{x:WORKS[0],y:WEBY+2*R+22,"text-anchor":"middle",class:"sm"});gt.textContent="Gegendruckzylinder";gW.appendChild(gt);
// Druckmarken: je Marke 4 Farbstriche (C,M,Y,K); jede Farbe erscheint, wenn die Marke ihr Werk passiert
const SP=1.7, TW=1.3, N=7, SPAN=N*RAP;
const marks=[];
for(let k=0;k<N;k++){
  const base=k*RAP, ticks=[];
  for(let c=0;c<4;c++){
    const tk=el("rect",{x:base+c*SP,y:WEBY-7,width:TW,height:20,fill:COL[c],opacity:0});
    gM.appendChild(tk); ticks.push(tk);
  }
  marks.push({base:base, x:base, ticks:ticks, printed:[false,false,false,false]});
}
document.getElementById("vlab").textContent="Bahngeschwindigkeit v = __V0__ m/min   ·   Span L = __LSPAN__ m (Werkabstand)   ·   Rapport L_R = π·D = __LR__ m (Markenabstand)";
let ang=0, off=0, last=performance.now();
function frame(now){
  const dt=Math.min(0.05,(now-last)/1000);last=now;
  const dx=V*dt; ang+=(V/R)*dt*180/Math.PI; off=(off+dx)%SPAN;
  // Marken bewegen, je Werk eine Farbe dazudrucken, sauber recyceln
  marks.forEach(mk=>{
    const xp=mk.x;
    const x=((mk.base+off+RAP)%SPAN)-RAP;   // gleichmaessig, wickelt perfekt
    mk.x=x;
    if(x < xp-SPAN*0.5){                      // frisch von links eingelaufen -> Farben loeschen
      for(let c=0;c<4;c++){mk.printed[c]=false; mk.ticks[c].setAttribute("opacity",0);}
    }
    for(let c=0;c<4;c++) mk.ticks[c].setAttribute("x", x+c*SP);
    WORKS.forEach((wx,i)=>{                    // Werk i druckt seine Farbe, sobald die Marke es passiert
      if(!mk.printed[i] && x>=wx){ mk.printed[i]=true; mk.ticks[i].setAttribute("opacity",0.95); flash[i]=1; }
    });
  });
  // Zylinder drehen (umgekehrte Richtung -> Oberflaeche laeuft mit der Bahn nach rechts)
  spokes.forEach(([su,sl],i)=>{const cx=WORKS[i];
    su.setAttribute("transform","rotate("+(-ang)+","+cx+","+(WEBY-R)+")");
    sl.setAttribute("transform","rotate("+ang+","+cx+","+(WEBY+R)+")");});
  // Druck-Blitz am Werk-Ring beim Markendruck
  for(let i=0;i<rings.length;i++){
    flash[i]=Math.max(0,flash[i]-dt*3.5);
    rings[i].setAttribute("stroke-width",(3+flash[i]*3.5).toFixed(1));
    rings[i].setAttribute("opacity",(0.85+flash[i]*0.15).toFixed(2));
  }
  // Sensoren blinken beim Markendurchlauf
  sens.forEach(s=>{let hit=false;
    marks.forEach(mk=>{ if(Math.abs(mk.x-s.x)<5) hit=true; });
    if(hit){s.dot.setAttribute("fill","#2ecc71");s.box.setAttribute("fill","#143a22");}
    else{s.dot.setAttribute("fill","#5a6275");s.box.setAttribute("fill","#1b2233");}});
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
</script></body></html>"""
    html = (tmpl.replace("__VPX__", f"{v_px:.1f}").replace("__RAP__", f"{rap_px:.1f}")
                .replace("__WORKS__", str(works)).replace("__COL__", str(cmyk))
                .replace("__V0__", f"{v0*60:.0f}").replace("__LR__", f"{L_R:.2f}")
                .replace("__LSPAN__", f"{L_span:.2f}").replace("__H__", str(height)))
    return html

# ----------------------------------------------------------------------------------
#  Physik / Reglerauslegung
# ----------------------------------------------------------------------------------
def pi_design(wc, phiR_deg, Tt, Ks=1.0):
    """Exakte PI-Auslegung (registerregelung Kap. 12) fuer die I-Tt-Strecke G(s)=Ks/s e^{-Tt s}.
       Liefert (Kp, Ti) oder (None, None) falls Phasenrand nicht erreichbar."""
    arg = np.radians(phiR_deg) + wc * Tt
    if arg >= np.pi / 2:
        return None, None
    Ti = np.tan(arg) / wc
    Kp = Ti * wc**2 / (Ks * np.sqrt(1 + (wc * Ti)**2))
    return Kp, Ti


class RapportClock:
    """Rapportgetakteter Sample&Hold-Trigger: feuert, sobald die Bahn um L_R vorgerueckt ist."""
    def __init__(self, L_R):
        self.L_R = L_R
        self.xi = 0.0

    def tick(self, v, dt):
        self.xi += abs(v) * dt
        if self.xi >= self.L_R:
            self.xi -= self.L_R
            return True
        return False


def smith_design(zeta, wn, Ks=1.0):
    """Smith-PI-Auslegung auf dem TOTZEITFREIEN Integrator (PDF Gl. 38): PT2 s^2+2*zeta*wn*s+wn^2.
       Kp = 2*zeta*wn/Ks,  Ti = 2*zeta/wn.  (wn nicht mehr durch die Totzeit begrenzt!)"""
    Kp = 2.0 * zeta * wn / Ks
    Ti = 2.0 * zeta / wn
    return Kp, Ti


class KalmanDOB:
    """Kalman-Filter mit augmentiertem Stoerzustand (Stoerbeobachter / Extended-State-Observer) je Kanal.
       ERSETZT den I-Anteil: statt den Fehler aufzuintegrieren, wird die konstante Stoergeschwindigkeit
       d online geschaetzt und per Vorsteuerung kompensiert (kein Integrator-Phasenverzug im Regelkreis).

       Modell (rapportgetaktet, Abtastung T_s), je Kanal ein 2-Zustands-Filter:
           x = [e, d];   e_{k+1} = e_k + T_s*(u_k + d_k) + w_e;   d_{k+1} = d_k + w_d   (Random-Walk)
           y_k = e_k + v_k
       -> e_hat entrauscht die Messung, d_hat schaetzt die Stoerung.
       lam skaliert das Prozessrauschen q_d der Stoerung: klein = glatt/traege, gross = schnell/rauschig.
       (q_d = (lam*3e-5)^2 empirisch kalibriert: lam=1 ~ 2 Takte Einschwingen, lam~3 ~ Deadbeat.)"""
    def __init__(self, n=3, lam=1.0, q_e=1e-12, r=9e-12):
        self.n = n
        self.q_e = q_e
        self.r = r
        self.q_d = (lam * 3e-5)**2
        self.reset()

    def reset(self):
        self.x = np.zeros((self.n, 2))                              # [e, d] je Kanal
        self.P = np.tile(np.array([[1e-6, 0.0], [0.0, 1e-6]]), (self.n, 1, 1))

    def step(self, y, u, Ts):
        """Ein Rapport-Takt. y = gemessenes e (n,), u = zuletzt angewandte Stellgeschw. (n,).
           Rueckgabe (e_hat, d_hat) je (n,)."""
        A = np.array([[1.0, Ts], [0.0, 1.0]])
        B = np.array([Ts, 0.0]); C = np.array([1.0, 0.0])
        Q = np.array([[self.q_e, 0.0], [0.0, self.q_d]])
        e_hat = np.zeros(self.n); d_hat = np.zeros(self.n)
        for k in range(self.n):
            xp = A @ self.x[k] + B * u[k]                          # Praediktion Zustand
            Pp = A @ self.P[k] @ A.T + Q                          # Praediktion Kovarianz
            S = C @ Pp @ C + self.r                               # Innovationskovarianz
            K = (Pp @ C) / S                                      # Kalman-Verstaerkung
            self.x[k] = xp + K * (y[k] - C @ xp)                 # Korrektur
            self.P[k] = (np.eye(2) - np.outer(K, C)) @ Pp
            e_hat[k] = self.x[k, 0]; d_hat[k] = self.x[k, 1]
        return e_hat, d_hat


class LengthDelay:
    """Verzoegert ein (Skalar- oder Vektor-)Signal um L Meter BAHNWEG (= Totzeit L/v, drehzahlinvariant,
       auch bei veraenderlicher v). step(xi, val): xi = aufsummierte Bahnlaenge; gibt val bei (xi-L)."""
    def __init__(self, L, dim=1):
        self.L = L; self.dim = dim
        self.xs = [0.0]; self.vs = [np.zeros(dim)]

    def step(self, xi, val):
        val = np.atleast_1d(np.asarray(val, float))
        self.xs.append(xi); self.vs.append(val)
        xq = xi - self.L
        if xq <= self.xs[0]:
            y = np.zeros(self.dim)
        else:
            arr = np.array(self.vs)                       # (n, dim)
            y = np.array([np.interp(xq, self.xs, arr[:, c]) for c in range(self.dim)])
        while len(self.xs) > 2 and self.xs[1] < xi - self.L:
            self.xs.pop(0); self.vs.pop(0)
        return y if self.dim > 1 else float(y[0])


def decouple_phi(v_tot, mode, om, vh1, vh2):
    """Entkoppler u = D*v auf der I-Tt-Kaskade (Kopplungsfaktor om = 1-kappa).
       ohne: u=v · dynamisch (Washout): Nachbar-Befehle um tau/2tau verzoegert aufgeschaltet
       (vh1, vh2 = v_tot der letzten beiden Rapport-Takte = t-tau, t-2tau) -> totzeitrichtig, exakt."""
    if mode == "ohne":
        return v_tot.copy()
    # dynamisch (Washout) (totzeitrichtig -> exakt fuer dieses Modell)
    return np.array([v_tot[0], v_tot[1] + om*vh1[0], v_tot[2] + om*vh1[1] + om*vh2[0]])


# ----------------------------------------------------------------------------------
#  Simulation:  Integrator-+-Totzeit-Kaskade (PDF Gl. 17 / Notebook simulate_pi_cascade)
#     phi_k(t) = Integral(u_k)          (Zylinderphase, INTEGRATOR)
#     e_j(t)   = phi_{j+1}(t) - phi_j(t-tau) + kappa * e_{j-1}(t-tau)   (Totzeit tau = L/v je Zone)
#  -> Geschwindigkeitssprung => Registerfehler RAMPT (Integrator)
#  -> e1 sofort, e2 nach tau, e3 nach 2tau  (echte Transport-Totzeit, Kaskade ueber alle Zonen)
# ----------------------------------------------------------------------------------
def simulate(cfg):
    """Vollstaendige Registersimulation (Integrator + Totzeit + Allzonen-Kaskade), zeitdiskreter
       rapportgetakteter PI + Entkoppler (ZOH). Rueckgabe: dict mit t, E, V, U, D, Kp, Ti, T_s, Tt, ..."""
    v0  = cfg["v0"]
    L   = cfg["L"]
    tau = L / v0                              # Transport-Totzeit je Zone = L/v (Span!)
    Tt  = tau                                 # Auslegungs-Totzeit der SISO-Strecke
    L_R = cfg.get("L_R", L)                   # Rapportlaenge = pi*D (Druckwalzen-Umfang, 1 Marke/Umdrehung)
    T_s = L_R / v0                            # Regler-Zykluszeit (unabhaengig von tau, wenn L_R != L)
    kappa = cfg.get("kappa", 0.6)            # konstanter Kopplungsfaktor (Zeitmittel des Washouts)
    om  = 1.0 - kappa                         # uebertragener Anteil im phi-Kaskadenmodell

    dt    = cfg["dt"]
    t     = np.arange(0.0, cfg["t_end"] + dt/2, dt)
    n     = len(t)
    Nd    = int(round(tau / dt))             # Totzeit in Abtastschritten

    ctrl_type = cfg.get("controller", "PI")
    if ctrl_type == "Smith":
        Kp, Ti = smith_design(cfg.get("zeta", 0.8), cfg.get("wn", 4.0))
    elif ctrl_type == "Kalman":
        Kp = cfg.get("kf_wcl", 2.0); Ti = np.inf                 # kein I-Anteil: der Stoerbeobachter uebernimmt
    else:
        Kp, Ti = pi_design(cfg["wc"], cfg["phiR"], Tt)
    control = cfg["control_on"] and (Kp is not None)
    kf = KalmanDOB(n=3, lam=cfg.get("kf_lam", 1.0)) if ctrl_type == "Kalman" else None

    # Stoerung (Geschwindigkeit) auf gewaehlte Zone -> wirkt wie ein Stell-dv (Integrator!)
    D = np.zeros((n, 3))
    z = cfg["dist_zone"] - 1; amp = cfg["dist_amp"] * 1e-3
    if cfg["dist_type"] == "Sprung":
        D[t >= cfg["dist_t0"], z] = amp
    elif cfg["dist_type"] == "Impuls":
        D[(t >= cfg["dist_t0"]) & (t < cfg["dist_t0"] + cfg["dist_dur"]), z] = amp

    # Feedforward-Sollwertbefehl (durch den Entkoppler -> v->e-Entkopplungsnachweis)
    Vc = np.zeros((n, 3))
    if abs(cfg.get("cmd_amp", 0.0)) > 0:
        Vc[t >= cfg.get("cmd_t0", 0.3), cfg["cmd_zone"] - 1] = cfg["cmd_amp"] * 1e-3

    rng = np.random.default_rng(cfg["seed"])
    noise_sig = (cfg.get("noise_mms", 0.0) * 1e-3) if cfg["noise_on"] else 0.0   # Geschw.-Rauschen [m/s]
    e0 = np.asarray(cfg["e0_um"], float) * 1e-6                                   # Anfangs-Registeroffset

    phi  = np.zeros((n, 4))                   # phi[:,0] = Master = 0
    eraw = np.zeros((n, 3))                   # physikalischer Registerfehler (ohne e0-Offset)
    E = np.zeros((n, 3)); V = np.zeros((n, 3)); U = np.zeros((n, 3)); N = np.zeros((n, 3))
    Vt = np.zeros((n, 3)); Ym = np.zeros((n, 3))   # v_tot- und Smith-Modell-Historie (fuer Totzeit)
    Ehat = np.zeros((n, 3)); Dhat = np.zeros((n, 3))   # Kalman-Schaetzungen (entrauschtes e, Stoerung d)
    I = np.zeros(3); ym = np.zeros(3)
    clock = RapportClock(L_R)
    e_held = np.zeros(3); v_pi_held = np.zeros(3); noise_held = np.zeros(3)
    u_kf_prev = np.zeros(3)                          # Kalman: zuletzt angewandte Stellgeschw. (ZOH) fuer die Praediktion
    ehat_held = np.zeros(3); dhat_held = np.zeros(3)
    decmode = cfg["decoupler"]; smith = (ctrl_type == "Smith")

    for i in range(n):
        # --- Strecke: phi integriert (Stellgroesse + Stoerung + Prozessrauschen) ---
        if i > 0:
            phi[i, 1:] = phi[i-1, 1:] + (U[i-1] + D[i-1] + N[i-1]) * dt
        p = phi[i-Nd] if i-Nd >= 0 else np.zeros(4)        # phi_j(t - tau)
        er = eraw[i-Nd] if i-Nd >= 0 else np.zeros(3)      # e_{j-1}(t - tau)
        eraw[i, 0] = phi[i, 1] - p[0]                      # e1 = phi1 (sofort)
        eraw[i, 1] = phi[i, 2] - p[1] + kappa * er[0]      # e2: phi1 & e1 um tau verzoegert
        eraw[i, 2] = phi[i, 3] - p[2] + kappa * er[1]      # e3: e2 um tau verzoegert -> 2tau ab Achse 1
        e_meas = eraw[i] + e0
        E[i] = e_meas

        # --- Messung rapportsynchron abtasten + halten; Prozessrauschen je Takt (ZOH) ---
        tick = (i == 0 or clock.tick(v0, dt))
        if tick:
            e_held = e_meas.copy()
            noise_held = rng.normal(0.0, noise_sig, 3) if noise_sig > 0 else np.zeros(3)

        # --- Regler ---
        if control and smith:
            # SMITH-PI: feine Stellung (jedes dt) ueber die Praediktion; I-Anteil auf gemessenem e
            ymd = Ym[i-Nd] if i-Nd >= 0 else np.zeros(3)   # ym(t - Tt)
            ehat = e_held + (ym - ymd)                     # praedizierter Fehler (Gl. 33/39)
            I = I + e_held * dt
            v_pi = -Kp * ehat - (Kp / Ti) * I
            ym = ym + v_pi * dt                            # Modell-Integrator (totzeitfrei, Ks=1)
        elif control and ctrl_type == "Kalman":
            # P-Regler + Kalman-Stoerbeobachter: der I-Anteil wird durch die Stoer-Vorsteuerung -d_hat ersetzt.
            # Der KF schaetzt aus e_held und der zuletzt angewandten Stellgeschw. u_kf_prev den Zustand [e, d].
            if tick:
                ehat_held, dhat_held = kf.step(e_held, u_kf_prev, T_s)
                v_pi_held = -Kp * ehat_held - dhat_held      # P auf entrauschtem ê + Stoerkompensation -d_hat
            v_pi = v_pi_held
        elif control:
            # PI: rapportgetaktet (ZOH) — neue Stellung nur bei neuer Messung
            if tick:
                I = I + e_held * T_s
                v_pi_held = -Kp * (e_held + I / Ti)
            v_pi = v_pi_held
        else:
            v_pi = np.zeros(3)
        Ym[i] = ym
        Ehat[i] = ehat_held; Dhat[i] = dhat_held

        v_tot = v_pi + Vc[i]
        if tick and ctrl_type == "Kalman":
            u_kf_prev = v_tot.copy()                        # bekannte Stellgroesse (ZOH) fuer die naechste Praediktion
        Vt[i] = v_tot
        vd1 = Vt[i-Nd]    if i-Nd   >= 0 else np.zeros(3)  # v_tot(t - tau)
        vd2 = Vt[i-2*Nd]  if i-2*Nd >= 0 else np.zeros(3)  # v_tot(t - 2tau)
        u = decouple_phi(v_tot, decmode, om, vd1, vd2)
        V[i] = v_tot; U[i] = u; N[i] = noise_held

    return dict(t=t, E=E.T, V=V.T, U=U.T, D=D.T, Kp=Kp, Ti=Ti, T_s=T_s, Tt=Tt,
                tau=tau, kappa=kappa, L_R=L_R, Ehat=Ehat.T, Dhat=Dhat.T)


# ----------------------------------------------------------------------------------
#  LiveSim:  fortwaehrende (Echtzeit-)Simulation, live verstellbare Liniengeschwindigkeit
#  Gleiches Modell wie simulate(); Verzoegerungen LAENGENBASIERT -> v darf sich jederzeit aendern.
# ----------------------------------------------------------------------------------
from collections import deque

class LiveSim:
    def __init__(self, L=0.6, L_R=None, kappa=0.6, dt=2e-3, window=25.0):
        self.L = L; self.L_R = L_R if L_R is not None else L   # Span L vs. Rapport L_R=pi*D
        self.kappa = kappa; self.om = 1.0 - kappa
        self.dt = dt; self.window = window
        self.reset()

    def reset(self):
        L = self.L
        self.t = 0.0; self.xi = 0.0; self.xi_tick = 0.0
        self.phi = np.zeros(4); self.e = np.zeros(3)
        self.I = np.zeros(3); self.ym = np.zeros(3)
        self.e_held = np.zeros(3); self.v_pi_held = np.zeros(3)
        self.u_held = np.zeros(3); self.noise_held = np.zeros(3); self.dist = np.zeros(3)
        self.u_ff = np.zeros(3)                       # optionale Vorsteuerung (wirkt direkt auf die Achse)
        self.u_kf_prev = np.zeros(3)                              # Kalman: zuletzt angewandte Stellgeschw. (ZOH)
        self.kf = KalmanDOB(n=3, lam=1.0)                        # Kalman-Stoerbeobachter (q_d wird live aus lam gesetzt)
        self.e_hat = np.zeros(3); self.d_hat = np.zeros(3)
        self.d_phi1 = LengthDelay(L); self.d_phi2 = LengthDelay(L)
        self.d_e1 = LengthDelay(L);   self.d_e2 = LengthDelay(L)
        self.d_ym = LengthDelay(L, dim=3)            # Smith-Modell ym ist 3-Vektor
        self.d_v1 = LengthDelay(L,   dim=3)          # v_tot(t-tau)
        self.d_v2 = LengthDelay(2*L, dim=3)          # v_tot(t-2tau)
        self.rng = np.random.default_rng(2024)
        m = int(self.window / (self.dt * 5)) + 4
        self.h_t = deque(maxlen=m); self.h_e = deque(maxlen=m)
        self.h_u = deque(maxlen=m); self.h_v = deque(maxlen=m)
        self._k = 0

    def step(self, p):
        dt = self.dt; v = max(0.05, p["v_line"]); L = self.L; L_R = self.L_R
        # 1) Strecke: phi integriert die letzte Stellgroesse + Stoerung + Rauschen
        self.xi += v * dt; self.t += dt
        self.phi[1:] += (self.u_held + self.u_ff + self.dist + self.noise_held) * dt
        # 2) Registerfehler aus phi mit Laengen-Totzeit (L Meter)
        phi1d = self.d_phi1.step(self.xi, self.phi[1])
        phi2d = self.d_phi2.step(self.xi, self.phi[2])
        e1 = self.phi[1]
        e1d = self.d_e1.step(self.xi, e1)
        e2 = self.phi[2] - phi1d + self.kappa * e1d
        e2d = self.d_e2.step(self.xi, e2)
        e3 = self.phi[3] - phi2d + self.kappa * e2d
        self.e = np.array([e1, e2, e3])
        # 3) Messung rapportsynchron abtasten/halten
        self.xi_tick += v * dt
        tick = self.xi_tick >= L_R
        if tick:
            self.xi_tick -= L_R
            self.e_held = self.e.copy()
            self.noise_held = self.rng.normal(0.0, p["noise_sig"], 3) if p["noise_sig"] > 0 else np.zeros(3)
        # 4) Regler
        Kp, Ti, T_s = p["Kp"], p["Ti"], L_R / v
        ym_d = self.d_ym.step(self.xi, self.ym)
        if p["control_on"] and p["controller"] == "Smith":
            ehat = self.e_held + (self.ym - ym_d)        # Praediktion (Gl. 33/39)
            self.I += self.e_held * dt
            v_pi = -Kp * ehat - (Kp / Ti) * self.I
            self.ym += v_pi * dt
        elif p["control_on"] and p["controller"] == "Kalman":
            if tick:
                self.kf.q_d = (p.get("kf_lam", 1.0) * 3e-5)**2   # Beobachter-Aggressivitaet live
                self.e_hat, self.d_hat = self.kf.step(self.e_held, self.u_kf_prev, T_s)
                self.v_pi_held = -Kp * self.e_hat - self.d_hat   # P auf entrauschtem ê + Stoer-Vorsteuerung (statt I)
            v_pi = self.v_pi_held
        elif p["control_on"]:
            if tick:
                self.I += self.e_held * T_s
                self.v_pi_held = -Kp * (self.e_held + self.I / Ti)
            v_pi = self.v_pi_held
        else:
            v_pi = np.zeros(3)
        # 5) Sollwert + Entkoppler (laengenbasierte Verzoegerung)
        v_tot = v_pi + p["cmd"]
        if p["controller"] == "Kalman" and tick:
            self.u_kf_prev = v_tot.copy()                # bekannte Stellgroesse (ZOH) fuer die naechste Praediktion
        vd1 = self.d_v1.step(self.xi, v_tot)
        vd2 = self.d_v2.step(self.xi, v_tot)
        self.u_held = decouple_phi(v_tot, p["decoupler"], self.om, vd1, vd2)
        # 6) Verlauf (jede 5. Probe)
        self._k += 1
        if self._k % 5 == 0:
            self.h_t.append(self.t); self.h_e.append(self.e.copy())
            self.h_u.append(self.u_held.copy()); self.h_v.append(v)

    def advance(self, sim_seconds, p):
        for _ in range(int(round(sim_seconds / self.dt))):
            self.step(p)


# ----------------------------------------------------------------------------------
#  Hochlauf-Szenario:  Bahngeschwindigkeit rampt von v_start auf v_end.
#  Laeuft auf dem LiveSim-Kern (LAENGENBASIERTE Totzeit -> v darf sich aendern; tau=L/v folgt live).
#  Registerfehler-Quelle: beim Beschleunigen erzeugt die endliche Achs-Nachfuehrung einen
#  Stoergeschwindigkeitsanteil ~ Bahnbeschleunigung:  d_acc = k_acc * dv/dt  (je Achse).
#  PI wird drehzahlgefuehrt (ωc bei grosser Totzeit reduziert); Smith/Kalman adaptieren via L/v selbst.
# ----------------------------------------------------------------------------------
def _ramp_design(controller, v, L, wc, phiR, zeta, wn, wcl):
    """Reglerparameter beim aktuellen v (m/s). PI: drehzahlgefuehrt, ωc so weit senken, bis auslegbar."""
    if controller == "Smith":
        return smith_design(zeta, wn)
    if controller == "Kalman":
        return wcl, np.inf
    wc_s = wc                                       # PI: bei grosser Totzeit ωc reduzieren
    Kp, Ti = pi_design(wc_s, phiR, L / v)
    while Kp is None and wc_s > 0.2:
        wc_s *= 0.85
        Kp, Ti = pi_design(wc_s, phiR, L / v)
    return (Kp, Ti) if Kp is not None else (0.2, 5.0)


def _ramp_profile(t, t_hold, t_ramp, v_start, v_end, smooth):
    """Geschwindigkeit v(t) und Beschleunigung a=dv/dt fuer die Rampe.
       smooth in [0,1] mischt lineares Profil (0, scharfe Ecken) mit Smoothstep-S-Kurve (1, verschliffen).
       Formfunktion f: [0,1]->[0,1]:  f = (1-s)*p + s*(3p^2-2p^3),  f' = (1-s) + 6s*p*(1-p).
       Die Rampendauer t_ramp bleibt bei jeder Glaettung erhalten (nur die Ecken werden gerundet)."""
    dv = v_end - v_start
    if t < t_hold:
        return v_start, 0.0
    if t >= t_hold + t_ramp or t_ramp <= 0:
        return v_end, 0.0
    p = (t - t_hold) / t_ramp
    s = smooth
    f  = (1 - s) * p + s * (3 * p**2 - 2 * p**3)
    fp = (1 - s) + 6 * s * p * (1 - p)              # df/dp
    v = v_start + dv * f
    a = dv * fp / t_ramp                            # dv/dt = dv * f' * (1/t_ramp)
    return v, a


def simulate_ramp(controller, L, L_R, kappa, v_start, v_end, t_hold, t_ramp, t_end,
                  k_acc, decoupler, wc, phiR, zeta, wn, wcl, kf_lam, smooth=0.0, ff_on=False):
    """Ein Hochlauf fuer EINEN Regler. Rueckgabe (t, E(3,N), v(N))  [v in m/s].
       smooth: Glaettung des Rampenprofils (0..1).  ff_on: Beschleunigungs-Vorsteuerung -k*a (hebt
       die Beschleunigungsstoerung auf, bevor sie zum Registerfehler wird)."""
    dt = 2e-3
    sim = LiveSim(L=L, L_R=L_R, kappa=kappa, dt=dt)
    n = int(round(t_end / dt)) + 1
    T = np.zeros(n); Vv = np.zeros(n); E = np.zeros((n, 3))
    for i in range(n):
        t = i * dt
        v, a = _ramp_profile(t, t_hold, t_ramp, v_start, v_end, smooth)
        sim.dist = np.full(3, k_acc * a)            # Beschleunigungsstoerung (Achs-Nachfuehrfehler)
        sim.u_ff = np.full(3, -k_acc * a) if ff_on else np.zeros(3)   # Vorsteuerung: bekannte Stoerung wegheben
        Kp, Ti = _ramp_design(controller, max(v, 0.05), L, wc, phiR, zeta, wn, wcl)
        p = dict(v_line=v, controller=controller, Kp=Kp, Ti=Ti, kf_lam=kf_lam,
                 control_on=(controller != "aus"), decoupler=decoupler, cmd=np.zeros(3), noise_sig=0.0)
        sim.step(p)
        T[i] = t; Vv[i] = v; E[i] = sim.e
    return T, E.T, Vv


# ----------------------------------------------------------------------------------
#  STREAMLIT-UI
# ----------------------------------------------------------------------------------
st.set_page_config(page_title="Registerregelung — Cockpit", page_icon="🎯", layout="wide")

COL_E = ["#C0392B", "#8E44AD", "#117A65"]      # e1, e2, e3
COL_U = ["#1F4E79", "#2E86C1", "#28B463"]      # u1, u2, u3
TOL_UM = 50.0                                   # Registertoleranz +/- um (Default; per Sidebar-Slider parametrierbar)


# ----------------------------------------------------------------------------------
#  Subplot-Formen robust (Plotly 6 fuegt add_hline/add_hrect/add_vline mit row/col
#  STILL KEINE Shapes hinzu -> Band, Null-Linien, Marker fehlen). Darum explizit via
#  add_shape mit "x domain"/"y domain"-Referenzen auf die jeweilige Subplot-Achse.
# ----------------------------------------------------------------------------------
def _axref(row):
    """(xref, yref)-Achsennamen einer make_subplots(rows, 1)-Zeile (1-basiert)."""
    n = "" if row == 1 else str(row)
    return f"x{n}", f"y{n}"

def add_tol_band(fig, tol, row=1, label=True):
    """Transparentes Toleranzband ±tol [µm] (grün) + gestrichelte Kanten auf Subplot-Zeile `row`."""
    xr, yr = _axref(row)
    fig.add_shape(type="rect", xref=f"{xr} domain", yref=yr, x0=0, x1=1, y0=-tol, y1=tol,
                  fillcolor="rgba(40,180,99,0.15)", line_width=0, layer="below")
    for y in (tol, -tol):
        fig.add_shape(type="line", xref=f"{xr} domain", yref=yr, x0=0, x1=1, y0=y, y1=y,
                      line=dict(color="rgba(40,180,99,0.6)", dash="dash", width=1), layer="below")
    if label:
        fig.add_annotation(xref=f"{xr} domain", yref=yr, x=0.0, y=tol, text=f"±{tol:.0f} µm",
                           showarrow=False, font=dict(size=11, color="#1e8449"),
                           xanchor="left", yanchor="bottom")

def add_hline_sp(fig, y, row=1, color="#888", dash="dot", width=1):
    """Horizontale Linie in Datenkoordinate y ueber die volle Breite von Subplot-Zeile `row`."""
    xr, yr = _axref(row)
    fig.add_shape(type="line", xref=f"{xr} domain", yref=yr, x0=0, x1=1, y0=y, y1=y,
                  line=dict(color=color, dash=dash, width=width), layer="below")

def add_vline_sp(fig, x, row=1, color="#E67E22", dash="dot", text=None):
    """Vertikale Linie bei Datenkoordinate x ueber die volle Hoehe von Subplot-Zeile `row`."""
    xr, yr = _axref(row)
    fig.add_shape(type="line", xref=xr, yref=f"{yr} domain", x0=x, x1=x, y0=0, y1=1,
                  line=dict(color=color, dash=dash, width=1))
    if text:
        fig.add_annotation(xref=xr, yref=f"{yr} domain", x=x, y=0.98, text=text, showarrow=False,
                           font=dict(size=11, color=color), xanchor="left", yanchor="top")

st.title("🎯 Registerregelung — Lern-Cockpit")
st.caption("4 Druckwerke · 3 Spans · Integrator-+-Totzeit-Kaskade ($e=\\int$, τ=L/v je Zone) · "
           "zeitdiskreter rapportgetakteter Regler (ZOH) — Modellbasis: `registercontrol.ipynb`")

# ---------------------------- Sidebar: Parameter ----------------------------------
with st.sidebar:
    st.header("⚙️ Parameter")

    with st.expander("🏗️ Maschine & Bahn", expanded=True):
        v_mmin = st.slider("Bahngeschwindigkeit v [m/min]", 30, 360, 120, 5,
                           help="Bestimmt Totzeit τ = L/v UND Reglertakt T_s = L_R/v (drehzahlinvariant). "
                                "Intern in m/s gerechnet (v[m/s] = v[m/min]/60).")
        v0 = v_mmin / 60.0                        # intern in m/s
        L = st.slider("Spanlänge L [m]", 0.2, 1.2, 0.6, 0.05,
                      help="Freie Bahnlänge zwischen zwei Druckwerken → bestimmt die **Transport-Totzeit** τ=L/v.")
        D_mm = st.slider("Druckwalzen-Ø D [mm]", 50, 400, 191, 1,
                         help="Durchmesser der Druckwalze → **Rapportlänge** L_R = π·D (Umfang, 1 Marke/Umdrehung) "
                              "→ **Reglertakt** T_s = L_R/v. Unabhängig vom Span: τ und T_s können verschieden sein.")
        L_R = np.pi * D_mm / 1000.0               # Rapportlaenge = Walzenumfang [m]
        c1, c2, c3 = st.columns(3)
        c1.metric("Totzeit τ = L/v", f"{L/v0*1000:.0f} ms")
        c2.metric("Reglertakt T_s = L_R/v", f"{L_R/v0*1000:.0f} ms")
        c3.metric("Rapport L_R = π·D", f"{L_R*1000:.0f} mm")
        st.caption(f"τ und T_s sind **{'≈ gleich' if abs(L_R-L)<0.01 else 'verschieden'}** "
                   f"(Span L={L:.2f} m, Rapport L_R={L_R:.3f} m). Geschwindigkeitssprung ⇒ Register **rampt** "
                   "(Integrator); e₁ sofort, e₂ nach τ, e₃ nach 2τ (Transport-Totzeit über den Span L).")

    with st.expander("🔗 Entkoppler", expanded=True):
        decoupler = st.radio("Entkopplungs-Modus", ["ohne", "dynamisch (Washout)"], index=1,
                             help="ohne: u=v · dynamisch (Washout): kompensiert den Nachbar-Befehl "
                                  "**totzeitrichtig** (um τ bzw. 2τ versetzt) — die transportkorrekte "
                                  "Washout-Entkopplung; macht die drei Kanäle exakt unabhängig.")
        decoupler = {"ohne": "ohne", "dynamisch (Washout)": "laufzeit"}[decoupler]

    with st.expander("🎚️ Regler", expanded=True):
        control_on = st.toggle("Regler aktiv", value=True)
        controller = st.radio("Reglertyp", ["PI", "Smith-PI", "Kalman-DOB"], horizontal=True,
            help="PI: rapportgetaktet, totzeitbegrenzt (φR+ωc·Tt<90°). "
                 "Smith-PI: Totzeitkompensator, stellt zwischen den Marken über die Prädiktion fein nach. "
                 "Kalman-DOB: P-Regler, dessen I-Anteil durch einen Kalman-Störbeobachter ersetzt wird — "
                 "die Störgeschwindigkeit wird geschätzt und vorgesteuert (kein Integrator-Phasenverzug).")
        controller = {"PI": "PI", "Smith-PI": "Smith", "Kalman-DOB": "Kalman"}[controller]
        # Defaults (werden je nach Reglertyp ueberschrieben)
        wc, phiR, zeta, wn = 1.5, 50, 0.8, 3.0
        kf_wcl, kf_lam = 2.0, 1.0
        if controller == "Smith":
            zeta = st.slider("Dämpfung ζ", 0.5, 1.2, 0.8, 0.05)
            wn = st.slider("Eigenfrequenz ωn [rad/s]", 1.0, 5.0, 3.0, 0.1,
                help="Smith hebt die Totzeitgrenze auf; begrenzt nur durch Modellgüte & Stellgröße "
                     "(Totzeitfehler: ωn·δ ≲ 0,3 → τ wird drehzahlgeführt).")
            _Kp, _Ti = smith_design(zeta, wn)
            c1, c2, c3 = st.columns(3)
            c1.metric("Kp", f"{_Kp:.2f}"); c2.metric("Ti [s]", f"{_Ti:.2f}")
            c3.metric("ωn·Tt", f"{wn*L/v0:.2f}")
        elif controller == "Kalman":
            kf_wcl = st.slider("Regelbandbreite ω_cl [rad/s]  (= Kp)", 0.5, 4.0, 2.0, 0.1,
                help="Nominelle Schleifenbandbreite des P-Anteils (Zeitkonstante ≈ 1/ω_cl auf dem Integrator).")
            kf_lam = st.slider("Störbeobachter-Reaktion λ", 0.2, 5.0, 1.0, 0.1,
                help="Skaliert das Prozessrauschen q_d der geschätzten Störung: klein = glatt/träge, "
                     "groß = schnell, aber rauschempfindlicher (~Deadbeat ab λ≈3).")
            c1, c2 = st.columns(2)
            c1.metric("Kp = ω_cl", f"{kf_wcl:.2f}")
            c2.metric("I-Anteil", "→ Störbeobachter")
            st.caption("Der Kalman-Filter schätzt **[e, d]** je Kanal; die Störgeschwindigkeit **d** wird "
                       "vorgesteuert (**−d̂**) und ersetzt so den I-Anteil. Ergebnis unten im Tab «Regelkreis».")
        else:
            wc = st.slider("Durchtrittsfrequenz ωc [rad/s]", 0.5, 4.0, 1.5, 0.1)
            phiR = st.slider("Phasenrand φR [°]", 30, 75, 50, 1)
            _Kp, _Ti = pi_design(wc, phiR, L / v0)
            if _Kp is None:
                st.error("φR + ωc·Tt ≥ 90° — Phasenrand nicht erreichbar. ωc senken oder φR erhöhen "
                         "(oder Reglertyp **Smith-PI** wählen).")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Kp", f"{_Kp:.2f}"); c2.metric("Ti [s]", f"{_Ti:.2f}")
                c3.metric("ωc·Tt", f"{wc*L/v0:.2f}")

    with st.expander("⚡ Störung", expanded=True):
        dist_type = st.radio("Typ", ["keine", "Sprung", "Impuls"], index=1, horizontal=True)
        dist_zone = st.selectbox("Zone (Druckwerk-Servo)", [1, 2, 3], index=0,
                                 help="Geschwindigkeitsstörung auf diese Achse/Zone.")
        dist_amp = st.slider("Amplitude [mm/s]", -3.0, 3.0, 1.0, 0.1)
        dist_t0 = st.slider("Startzeit t0 [s]", 0.0, 5.0, 0.5, 0.1)
        dist_dur = st.slider("Impulsdauer [s]", 0.05, 2.0, 0.3, 0.05,
                             help="Nur bei Typ = Impuls.")

    with st.expander("🎯 Sollwert-Korrektur (durch Entkoppler)", expanded=False):
        st.caption("Ein Stellbefehl auf EINE Achse — geht durch den Entkoppler. So sieht man direkt, "
                   "ob die Nachbarn entkoppelt bleiben (PI ggf. aus).")
        cmd_on = st.toggle("Sollwert-Korrektur aktiv", value=False)
        cmd_zone = st.selectbox("Achse", [1, 2, 3], index=0, key="cmd_zone")
        cmd_amp = st.slider("Befehl [mm/s]", -2.0, 2.0, 1.0, 0.1, key="cmd_amp", disabled=not cmd_on)
        cmd_t0 = st.slider("Startzeit [s]", 0.0, 5.0, 0.5, 0.1, key="cmd_t0", disabled=not cmd_on)

    with st.expander("🔊 Prozessrauschen", expanded=False):
        noise_on = st.toggle("Prozessrauschen EIN", value=False)
        noise_mms = st.slider("Prozessrauschen σ [mm/s]", 0.0, 0.5, 0.05, 0.01,
                              disabled=not noise_on,
                              help="Breitbandiges Geschwindigkeitsrauschen auf die Achsen (Bahnflattern). "
                                   "Der Integrator macht daraus eine Registerstreuung — der PI kämpft dagegen.")
        seed = st.number_input("Seed", 0, 9999, 42, 1, disabled=not noise_on)

    with st.expander("🎯 Toleranzband & Anzeige", expanded=True):
        TOL_UM = st.slider("Registertoleranz ± [µm]", 5, 200, 50, 5,
                           help="Transparentes Band um e=0. Zeigt an, wann der Registerfehler innerhalb der "
                                "Toleranz liegt; steuert auch die Ausregelzeit-Kennzahl (Zeit bis |e| dauerhaft "
                                "im Band bleibt). Gilt für Regelkreis- und Live-Plot.")

    with st.expander("🎬 Szenario & Numerik", expanded=False):
        e1_0 = st.slider("Anfangsfehler e1(0) [µm]", -300, 300, 0, 10)
        e2_0 = st.slider("Anfangsfehler e2(0) [µm]", -300, 300, 0, 10)
        e3_0 = st.slider("Anfangsfehler e3(0) [µm]", -300, 300, 0, 10)
        t_end = st.slider("Simulationszeit [s]", 2.0, 30.0, 12.0, 1.0)
        dt = st.select_slider("Zeitschritt dt [s]", [2e-3, 1e-3, 5e-4], value=1e-3)

cfg = dict(v0=v0, L=L, L_R=L_R, decoupler=decoupler, control_on=control_on, wc=wc, phiR=phiR,
           dist_type=dist_type, dist_zone=dist_zone, dist_amp=dist_amp, dist_t0=dist_t0,
           dist_dur=dist_dur, noise_on=noise_on, noise_mms=noise_mms, seed=int(seed),
           e0_um=(e1_0, e2_0, e3_0), t_end=t_end, dt=dt,
           cmd_amp=(cmd_amp if cmd_on else 0.0), cmd_zone=cmd_zone, cmd_t0=cmd_t0,
           controller=controller, zeta=zeta, wn=wn, kf_wcl=kf_wcl, kf_lam=kf_lam)

# ---------------------------- Maschinen-Animation (oben) --------------------------
with st.expander("🏭 Maschinen-Animation — 4 Druckwerke, Bahn, Druckmarken & Sensoren", expanded=True):
    components.html(machine_animation_html(v0, L, L_R, decoupler), height=345, scrolling=False)
    st.caption("Die Bahn läuft mit der eingestellten Geschwindigkeit; Druck- und Gegendruckzylinder "
               "rotieren synchron. Pro Rapport trägt die Bahn eine Druckmarke — der Sensor jedes Werks "
               "blinkt grün, wenn eine Marke seinen Strahl kreuzt. Ändere `v` links → die Animation wird schneller.")

# ---------------------------- Tabs ------------------------------------------------
tab_loop, tab_live, tab_ramp, tab_dec, tab_wo, tab_help = st.tabs(
    ["🎛️ Regelkreis", "📡 Live-Betrieb", "🚀 Hochlauf-Vergleich", "🔗 Entkopplung",
     "〰️ Washout-Theorie", "📖 Theorie & Hilfe"])

# ====================  TAB 1: Regelkreis (Hauptsimulation)  ========================
with tab_loop:
    res = simulate(cfg)
    t, E, V, U = res["t"], res["E"], res["V"], res["U"]

    # Kennzahlen
    pk = np.abs(E).max(axis=1) * 1e6
    rms = np.sqrt((E**2).mean(axis=1)) * 1e6
    settle = []
    for j in range(3):
        within = np.abs(E[j]) * 1e6 <= TOL_UM
        idx = np.where(~within)[0]
        settle.append(t[idx[-1]] if len(idx) else 0.0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Reglertakt T_s", f"{res['T_s']*1000:.0f} ms",
              help="T_s = L_R/v — sinkt mit steigender Bahngeschwindigkeit (drehzahlinvariant).")
    k2.metric("max |e| [µm]", f"{pk.max():.0f}",
              delta=f"e{int(np.argmax(pk))+1}", delta_color="off")
    k3.metric("RMS e (alle) [µm]", f"{np.sqrt((E**2).mean())*1e6:.1f}")
    k4.metric(f"Ausregelzeit (±{TOL_UM:.0f}µm)", f"{max(settle):.1f} s")

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        row_heights=[0.46, 0.27, 0.27],
                        subplot_titles=(
                            "Registerfehler e₁, e₂, e₃ (t) — kontinuierlich, alle Zonen gekoppelt",
                            "Regler-Ausgänge v₁, v₂, v₃ (ZOH-Treppen)",
                            "Entkoppler-/Achs-Stellgrößen u₁, u₂, u₃ (ZOH-Treppen)"))
    # Toleranzband (± TOL_UM, transparent grün) — zeigt, wann der Fehler in der Toleranz liegt
    add_tol_band(fig, TOL_UM, row=1)
    add_hline_sp(fig, 0, row=1, color="#888", dash="dot")
    for j in range(3):
        fig.add_trace(go.Scatter(x=t, y=E[j]*1e6, mode="lines", name=f"e{j+1}",
                      line=dict(color=COL_E[j], width=2.6)), row=1, col=1)
    for k in range(3):
        fig.add_trace(go.Scatter(x=t, y=V[k]*1e3, mode="lines", name=f"v{k+1}",
                      line=dict(color=COL_U[k], width=1.7, shape="hv")), row=2, col=1)
    for k in range(3):
        fig.add_trace(go.Scatter(x=t, y=U[k]*1e3, mode="lines", name=f"u{k+1}",
                      line=dict(color=COL_U[k], width=1.7, shape="hv")), row=3, col=1)
    # Stoerungsmarkierung
    if cfg["dist_type"] != "keine":
        add_vline_sp(fig, cfg["dist_t0"], row=1, color="#E67E22", text="Störung")
    fig.update_yaxes(title_text="e_j [µm]", row=1, col=1)
    fig.update_yaxes(title_text="v_k [mm/s]", row=2, col=1)
    fig.update_yaxes(title_text="u_k [mm/s]", row=3, col=1)
    fig.update_xaxes(title_text="Zeit t [s]", row=3, col=1)
    fig.update_layout(template="plotly_white", height=720, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.06),
                      margin=dict(l=60, r=20, t=40, b=40))
    st.plotly_chart(fig, use_container_width=True)

    cc = st.columns(3)
    for j in range(3):
        cc[j].metric(f"e{j+1}: Spitze / RMS / Endwert [µm]",
                     f"{pk[j]:.0f} / {rms[j]:.0f} / {E[j,-1]*1e6:+.0f}")

    # --- Kalman-Störbeobachter: geschätzte Störung d̂ vs. wahre Störung d ---
    if cfg["controller"] == "Kalman" and cfg["control_on"]:
        Dhat, Dtrue = res["Dhat"], res["D"]
        figk = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                             subplot_titles=("Geschätzte Störgeschwindigkeit d̂ (Beobachter) vs. wahre Störung d",
                                             "Entrauschter Schätzfehler ê − e (Kalman-Innovation)"))
        for j in range(3):
            figk.add_trace(go.Scatter(x=t, y=Dhat[j]*1e3, mode="lines", name=f"d̂{j+1}",
                           line=dict(color=COL_E[j], width=2.2)), row=1, col=1)
        for j in range(3):
            if np.any(Dtrue[j] != 0):
                figk.add_trace(go.Scatter(x=t, y=Dtrue[j]*1e3, mode="lines", name=f"d{j+1} (wahr)",
                               line=dict(color=COL_E[j], width=1.3, dash="dot")), row=1, col=1)
        for j in range(3):
            figk.add_trace(go.Scatter(x=t, y=(res["Ehat"][j]-E[j])*1e6, mode="lines",
                           name=f"ê−e ({j+1})", showlegend=False,
                           line=dict(color=COL_U[j], width=1.4)), row=1, col=2)
        add_hline_sp(figk, 0, row=1, color="#888", dash="dot")
        figk.update_yaxes(title_text="d [mm/s]", row=1, col=1)
        figk.update_yaxes(title_text="ê−e [µm]", row=1, col=2)
        figk.update_xaxes(title_text="t [s]", row=1, col=1); figk.update_xaxes(title_text="t [s]", row=1, col=2)
        figk.update_layout(template="plotly_white", height=340, hovermode="x unified",
                           legend=dict(orientation="h", y=-0.25), margin=dict(l=55, r=15, t=45, b=40))
        st.plotly_chart(figk, use_container_width=True)
        st.caption("Der Störbeobachter zieht **d̂** (durchgezogen) an die wahre Störung **d** (gepunktet) heran; "
                   "die Vorsteuerung **−d̂** ersetzt den I-Anteil und macht den stationären Fehler zu Null — "
                   "**ohne** den Phasenverzug eines Integrators. Für **e₁** ist das Beobachtermodell exakt "
                   "(reiner Integrator, keine Totzeit); für **e₂, e₃** wirkt die Transport-Totzeit als kleiner "
                   "Schätzverzug, der stationär aber verschwindet.")

    _dt = cfg['dist_type']
    ctrl_desc = {
        "Smith": "**Smith-PI** (Totzeitkompensator, feine Stellung über Prädiktion)",
        "Kalman":"**P-Regler + Kalman-Störbeobachter** (I-Anteil ersetzt durch Störschätzung −d̂)",
    }.get(cfg['controller'], f"**rapportgetaktete PI** (Takt {res['T_s']*1000:.0f} ms)")
    st.info(
        f"**Was passiert hier?** Eine **{_dt}**-Störung ({cfg['dist_amp']:+.1f} mm/s auf Zone "
        f"{cfg['dist_zone']}) wirkt wie ein Stell-$\\Delta v$. Weil der Registerfehler ein **Integrator** "
        f"ist, **rampt** $e$ bei einem Sprung (ohne Regler). Die Störung erreicht $e_1$ sofort, $e_2$ erst "
        f"nach der **Totzeit** $\\tau=L/v={res['tau']*1000:.0f}$ ms, $e_3$ nach $2\\tau$ — echte "
        f"Transport-Totzeit, Kaskade über **alle** Zonen. Der {ctrl_desc} regelt jeden Kanal aus; "
        f"{'**dynamische (Washout-)Entkopplung** → drei unabhängige SISO-Schleifen' if cfg['decoupler']=='laufzeit' else '**ohne** Entkoppler → volle Querkopplung'}.")

# ====================  TAB Live-Betrieb (fortwaehrend)  ===========================
with tab_live:
    import time
    st.subheader("Fortwährender Betrieb — wie an der echten Anlage")
    st.caption("Die Simulation läuft **kontinuierlich** weiter; Liniengeschwindigkeit, Regler und "
               "Entkoppler sind **im laufenden Betrieb** verstellbar. Störungen per Knopfdruck einbringen.")

    if "lsim" not in st.session_state:
        st.session_state.lsim = LiveSim(L=L, L_R=L_R, kappa=cfg.get("kappa", 0.6))
        st.session_state.lsim_geom = (L, L_R)
        st.session_state.lrun = False
        st.session_state.lwall = None
        st.session_state.ldist_until = None
    elif st.session_state.get("lsim_geom") != (L, L_R):
        # Span/Durchmesser in der Sidebar geaendert -> Live-Sim mit neuer Geometrie frisch aufsetzen
        st.session_state.lsim = LiveSim(L=L, L_R=L_R, kappa=cfg.get("kappa", 0.6))
        st.session_state.lsim_geom = (L, L_R)
        st.session_state.ldist_until = None
    s = st.session_state.lsim

    b = st.columns([1, 1, 1, 2, 2])
    if b[0].button("▶ Start", use_container_width=True):
        st.session_state.lrun = True; st.session_state.lwall = None
    if b[1].button("⏸ Pause", use_container_width=True):
        st.session_state.lrun = False
    if b[2].button("⟲ Reset", use_container_width=True):
        s.reset(); st.session_state.ldist_until = None
    b[3].slider("Sim-Tempo (×Echtzeit)", 0.25, 4.0, 1.0, 0.25, key="lv_speed")
    b[4].markdown(f"**Status:** {'🟢 läuft' if st.session_state.lrun else '⏸ pausiert'}  ·  "
                  f"t = {s.t:6.1f} s")

    c = st.columns(3)
    c[0].slider("Liniengeschwindigkeit v [m/min]", 30, 360, 120, 5, key="lv_v",
                help="Live verstellbar! Ändert Totzeit τ=L/v und Reglertakt T_s=L_R/v.")
    c[1].selectbox("Entkoppler", ["ohne", "dynamisch (Washout)"], index=1, key="lv_dec")
    c[2].selectbox("Regler", ["aus", "PI", "Smith-PI", "Kalman-DOB"], index=2, key="lv_ctrl")

    cp = st.columns(3)
    if st.session_state.lv_ctrl == "Smith-PI":
        cp[0].slider("ζ", 0.5, 1.2, 0.8, 0.05, key="lv_zeta")
        cp[1].slider("ωn [rad/s]", 1.0, 5.0, 3.0, 0.1, key="lv_wn")
    elif st.session_state.lv_ctrl == "PI":
        cp[0].slider("ωc [rad/s]", 0.5, 4.0, 1.5, 0.1, key="lv_wc")
        cp[1].slider("φR [°]", 30, 75, 50, 1, key="lv_phiR")
    elif st.session_state.lv_ctrl == "Kalman-DOB":
        cp[0].slider("ω_cl [rad/s] (=Kp)", 0.5, 4.0, 2.0, 0.1, key="lv_wcl")
        cp[1].slider("Beobachter λ", 0.2, 5.0, 1.0, 0.1, key="lv_lam")
    cp[2].slider("Prozessrauschen σ [mm/s]", 0.0, 0.4, 0.0, 0.02, key="lv_noise")

    d = st.columns([1, 1, 1.3, 1.3, 1.3])
    d[0].selectbox("Stör-Zone", [1, 2, 3], index=0, key="lv_dz")
    d[1].slider("Amplitude [mm/s]", -2.0, 2.0, 0.8, 0.1, key="lv_damp")
    if d[2].button("⚡ Sprung", use_container_width=True):
        s.dist = np.zeros(3); s.dist[st.session_state.lv_dz - 1] = st.session_state.lv_damp * 1e-3
        st.session_state.ldist_until = None
    if d[3].button("💥 Impuls (0,4 s)", use_container_width=True):
        s.dist = np.zeros(3); s.dist[st.session_state.lv_dz - 1] = st.session_state.lv_damp * 1e-3
        st.session_state.ldist_until = s.t + 0.4
    if d[4].button("✖ Störung aus", use_container_width=True):
        s.dist = np.zeros(3); st.session_state.ldist_until = None

    @st.fragment(run_every="0.1s")
    def live_panel():
        s = st.session_state.lsim
        now = time.time()
        if st.session_state.lwall is None:
            st.session_state.lwall = now
        dtw = now - st.session_state.lwall
        st.session_state.lwall = now
        if st.session_state.lrun:
            v = st.session_state.lv_v / 60.0             # m/min -> m/s (intern)
            ctrl = {"aus": "aus", "PI": "PI",
                    "Smith-PI": "Smith", "Kalman-DOB": "Kalman"}[st.session_state.lv_ctrl]
            kf_lam = 1.0
            if ctrl == "Smith":
                Kp, Ti = smith_design(st.session_state.lv_zeta, st.session_state.lv_wn)
            elif ctrl == "PI":
                Kp, Ti = pi_design(st.session_state.lv_wc, st.session_state.lv_phiR, L / v)
                if Kp is None:
                    Kp, Ti = 0.0, 1.0
            elif ctrl == "Kalman":
                Kp, Ti = st.session_state.lv_wcl, np.inf
                kf_lam = st.session_state.lv_lam
            else:
                Kp, Ti = 1.0, 1.0
            dec = {"ohne": "ohne", "dynamisch (Washout)": "laufzeit"}[st.session_state.lv_dec]
            nz = st.session_state.lv_noise * 1e-3
            if st.session_state.ldist_until is not None and s.t >= st.session_state.ldist_until:
                s.dist = np.zeros(3); st.session_state.ldist_until = None
            p = dict(v_line=v, controller=ctrl, Kp=Kp, Ti=Ti, kf_lam=kf_lam,
                     control_on=(ctrl != "aus"), decoupler=dec, cmd=np.zeros(3), noise_sig=nz)
            s.advance(min(dtw * st.session_state.lv_speed, 0.4), p)

        if len(s.h_t) < 2:
            st.info("▶ **Start** drücken — dann läuft die Anlage fortwährend. Während des Laufs "
                    "Geschwindigkeit/Regler/Entkoppler verstellen und Störungen einbringen.")
            return
        t = np.array(s.h_t); E = np.array(s.h_e).T * 1e6; U = np.array(s.h_u).T * 1e3
        vh = np.array(s.h_v)
        t0 = max(0.0, t[-1] - s.window)
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                            row_heights=[0.5, 0.27, 0.23],
                            subplot_titles=("Registerfehler e₁, e₂, e₃ [µm]",
                                            "Achs-Stellgrößen u₁, u₂, u₃ [mm/s]",
                                            "Liniengeschwindigkeit v [m/min]"))
        add_tol_band(fig, TOL_UM, row=1)
        add_hline_sp(fig, 0, row=1, color="#888", dash="dot")
        for j in range(3):
            fig.add_trace(go.Scatter(x=t, y=E[j], mode="lines", name=f"e{j+1}",
                          line=dict(color=COL_E[j], width=2.2)), row=1, col=1)
        for k in range(3):
            fig.add_trace(go.Scatter(x=t, y=U[k], mode="lines", name=f"u{k+1}", showlegend=False,
                          line=dict(color=COL_U[k], width=1.6)), row=2, col=1)
        fig.add_trace(go.Scatter(x=t, y=vh*60, mode="lines", name="v", showlegend=False,
                      line=dict(color="#E67E22", width=2)), row=3, col=1)
        fig.update_xaxes(range=[t0, t[-1] + 0.1], row=3, col=1, title_text="Zeit t [s]")
        fig.update_yaxes(title_text="e [µm]", row=1, col=1)
        fig.update_layout(template="plotly_white", height=600, hovermode="x unified",
                          legend=dict(orientation="h", y=-0.05), margin=dict(l=55, r=15, t=35, b=35),
                          uirevision="live")
        st.plotly_chart(fig, use_container_width=True)
        emax = np.abs(np.array(s.h_e)[-1]) * 1e6
        m = st.columns(4)
        m[0].metric("v aktuell", f"{vh[-1]*60:.0f} m/min")
        m[1].metric("Totzeit τ=L/v", f"{L/vh[-1]*1000:.0f} ms")
        m[2].metric("|e| aktuell [µm]", f"{emax.max():.0f}")
        if st.session_state.lv_ctrl == "Kalman-DOB":
            m[3].metric("Störschätzung d̂ [mm/s]", f"{s.d_hat[st.session_state.lv_dz-1]*1e3:+.2f}",
                        help="Vom Kalman-Störbeobachter geschätzte Störgeschwindigkeit der Stör-Zone "
                             "(wird als −d̂ vorgesteuert und ersetzt den I-Anteil).")
        else:
            m[3].metric("Regler", st.session_state.lv_ctrl)

    live_panel()

# ====================  TAB Hochlauf-Vergleich  ===================================
with tab_ramp:
    st.subheader("Hochlauf: Bahngeschwindigkeit rampt auf den Endwert — welcher Regler hält das Register?")
    st.caption("Beim Beschleunigen erzeugt die endliche **Achs-Nachführung** einen Registerfehler ∝ **dv/dt** "
               "(Beschleunigungsstörung). Der Hochlauf läuft auf dem **längenbasierten** Modell — die Totzeit "
               "τ=L/v folgt der Geschwindigkeit live. Alle drei Regler fahren **denselben** Hochlauf; die "
               "Reglerparameter stammen aus der Sidebar (der PI wird drehzahlgeführt).")

    rq = st.columns(4)
    v0_mmin = rq[0].slider("Start v [m/min]", 30, 300, 60, 5, key="rmp_v0")
    ve_mmin = rq[1].slider("Endwert v [m/min]", 60, 360, 300, 5, key="rmp_ve",
                           help="Zielgeschwindigkeit, auf die hochgerampt wird.")
    t_ramp  = rq[2].slider("Rampenzeit [s]", 0.5, 10.0, 4.0, 0.5, key="rmp_tr",
                           help="Dauer der Rampe — bleibt bei jeder Glättung erhalten.")
    k_acc_mm = rq[3].slider("Achs-Nachführfehler [mm/s pro m/s²]", 0.0, 3.0, 1.0, 0.1, key="rmp_ka",
                            help="Beschleunigungsstörung d = k·(dv/dt) je Achse. 0 = ideale Nachführung (kein Fehler).")

    rq2 = st.columns([2, 1.4, 2.6])
    smooth = rq2[0].slider("Rampen-Glättung", 0.0, 1.0, 0.0, 0.05, key="rmp_smooth",
                           help="0 = lineare Rampe (scharfe Ecken, Beschleunigung springt). "
                                "1 = S-Kurve (Ecken verschliffen, Beschleunigung startet/endet weich). "
                                "Dauer bleibt gleich → höhere Spitzenbeschleunigung bei mehr Glättung.")
    ff_on = rq2[1].toggle("Vorsteuerung", value=False, key="rmp_ff",
                          help="Beschleunigungs-Vorsteuerung: die (bekannte) Störung −k·a wird direkt "
                               "aufgeschaltet → hebt den Registerfehler auf, bevor er entsteht (FF + Feedback).")

    t_hold = 1.0
    v_start = v0_mmin / 60.0; v_end = ve_mmin / 60.0
    a_ramp = (v_end - v_start) / t_ramp
    a_peak = a_ramp * (1.0 + 0.5 * smooth)               # Smoothstep: Spitze = a_lin*(1+0.5s)
    d_peak = abs(k_acc_mm * 1e-3 * a_peak) * 1e3         # Störspitze [mm/s]
    rq2[2].caption(f"v: **{v0_mmin} → {ve_mmin} m/min** in {t_ramp:.1f} s"
                   f"{' (linear)' if smooth == 0 else ' (S-Kurve, Ecken verschliffen)'}  ·  "
                   f"Spitzenbeschleunigung a = **{a_peak:.2f} m/s²**  ·  Störspitze ≈ **{d_peak:.2f} mm/s**"
                   f"{'  ·  Vorsteuerung **EIN**' if ff_on else ''}.")
    dec_ramp = st.radio("Entkoppler", ["dynamisch (Washout)", "ohne"], index=0, horizontal=True, key="rmp_dec")
    dec_int = {"dynamisch (Washout)": "laufzeit", "ohne": "ohne"}[dec_ramp]
    t_end = t_hold + t_ramp + 5.0

    @st.cache_data(show_spinner="Hochlauf wird für PI · Smith-PI · Kalman-DOB gerechnet …")
    def _run_ramp_all(L, L_R, kappa, v_start, v_end, t_hold, t_ramp, t_end, k_acc, dec,
                      wc, phiR, zeta, wn, wcl, kf_lam, smooth, ff_on):
        out = {}
        for name, ctrl in [("PI", "PI"), ("Smith-PI", "Smith"), ("Kalman-DOB", "Kalman")]:
            out[name] = simulate_ramp(ctrl, L, L_R, kappa, v_start, v_end, t_hold, t_ramp, t_end,
                                      k_acc, dec, wc, phiR, zeta, wn, wcl, kf_lam, smooth, ff_on)
        return out

    RES = _run_ramp_all(L, L_R, cfg.get("kappa", 0.6), v_start, v_end, t_hold, t_ramp, t_end,
                        k_acc_mm * 1e-3, dec_int, wc, phiR, zeta, wn, kf_wcl, kf_lam, smooth, ff_on)
    CCTRL = {"PI": "#2E86C1", "Smith-PI": "#E67E22", "Kalman-DOB": "#117A65"}

    # Kennzahlen je Regler (max|e| über die Zonen)
    t_ramp_end = t_hold + t_ramp
    rows = []
    for name, (T, E, V) in RES.items():
        maxe = np.abs(E).max(axis=0)
        within = maxe * 1e6 <= TOL_UM
        idx = np.where(~within & (T >= t_hold))[0]
        tset = (T[idx[-1]] - t_ramp_end) if len(idx) else 0.0
        rows.append(dict(name=name, peak=maxe.max() * 1e6, rms=np.sqrt((E**2).mean()) * 1e6,
                         tset=max(0.0, tset), fin=maxe[-1] * 1e6))
    best = min(rows, key=lambda r: r["rms"])["name"]     # bester = kleinster RMS über den Hochlauf

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.68, 0.32],
                        subplot_titles=("Registerfehler max|eⱼ| je Regler [µm] — kleiner = besser",
                                        "Bahngeschwindigkeit v(t) [m/min]"))
    add_tol_band(fig, TOL_UM, row=1)
    add_hline_sp(fig, 0, row=1, color="#888", dash="dot")
    add_vline_sp(fig, t_ramp_end, row=1, color="#888", text="Rampe endet")
    for name, (T, E, V) in RES.items():
        maxe = np.abs(E).max(axis=0) * 1e6
        fig.add_trace(go.Scatter(x=T, y=maxe, mode="lines", name=name + (" 🏆" if name == best else ""),
                      line=dict(color=CCTRL[name], width=2.6)), row=1, col=1)
    Tv, _, Vv = RES["PI"]
    fig.add_trace(go.Scatter(x=Tv, y=Vv * 60, mode="lines", name="v", showlegend=False,
                  line=dict(color="#7f8c8d", width=2)), row=2, col=1)
    fig.update_yaxes(title_text="max|e| [µm]", row=1, col=1)
    fig.update_yaxes(title_text="v [m/min]", row=2, col=1)
    fig.update_xaxes(title_text="Zeit t [s]", row=2, col=1)
    fig.update_layout(template="plotly_white", height=560, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.04), margin=dict(l=60, r=20, t=45, b=40))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"### 🏆 Beste Lösung für diesen Hochlauf: **{best}**  *(kleinster RMS-Registerfehler)*")
    cols = st.columns(3)
    for col, r in zip(cols, rows):
        with col:
            star = "🏆 " if r["name"] == best else ""
            col.markdown(f"<span style='color:{CCTRL[r['name']]};font-weight:700'>{star}{r['name']}</span>",
                         unsafe_allow_html=True)
            col.metric("Spitze max|e| [µm]", f"{r['peak']:.0f}")
            col.metric("RMS über Hochlauf [µm]", f"{r['rms']:.1f}")
            col.metric(f"Ausregeln nach Rampe (±{TOL_UM:.0f}µm)", f"{r['tset']:.2f} s")

    ff_hint = ("\n\n**Vorsteuerung EIN:** die bekannte Beschleunigungsstörung wird als $-k\\,a$ direkt "
               "aufgeschaltet und **hebt den Fehler nahezu auf**, bevor die Rückführung überhaupt reagieren "
               "muss — der Reglertyp wird zweitrangig. Das ist das Prinzip **Feedforward + Feedback**: die "
               "Vorsteuerung erledigt den bekannten Anteil, die Rückführung nur den Rest." if ff_on else
               "\n\n**Tipp:** Schalte die **Vorsteuerung** ein — sie kennt das Rampenprofil und kompensiert die "
               "Beschleunigungsstörung, bevor sie zum Registerfehler wird.")
    sm_hint = ("  Die **Glättung** verschleift die Ecken des Geschwindigkeitsprofils (S-Kurve): die "
               "Beschleunigung springt nicht mehr, sondern startet/endet weich — **gleiche Rampendauer**, dafür "
               "höhere Spitzenbeschleunigung (der Registerfehler wird glatter, seine Spitze aber nicht kleiner).")
    st.info(
        "**Warum entsteht der Fehler?** Während der Beschleunigung wirkt eine "
        "Störgeschwindigkeit ($d=k\\cdot a$) auf die Achsen — der Integrator macht daraus einen "
        "aufsteigenden Registerfehler, bis der Regler ihn ausgleicht. Endet die Rampe, verschwindet die "
        "Störung wieder (zweiter Ausschlag). **Ohne** Regler liefe $e$ voll weg." + sm_hint + "\n\n"
        "**Was man sieht (ohne Vorsteuerung):** Der **Smith-Prädiktor** hält die kleinste Spitze (sein Modell "
        "folgt der Totzeit $\\tau=L/v$ live), der **Kalman-DOB** regelt am schnellsten aus (er **schätzt** die "
        "Beschleunigungsstörung und steuert sie vor), der **PI** ist durch die Totzeit bandbreitenbegrenzt und "
        "braucht am längsten." + ff_hint)

# ====================  TAB 2: Entkopplung (v->e Map)  =============================
with tab_dec:
    st.subheader("Steuerpfad-Entkopplung: Spitzen-Querkopplung-Matrix")
    st.markdown(
        "Kommandiere **nur eine Achse** (Einheits-Sollwertbefehl durch den Entkoppler), kein PI, keine "
        "Störung. Eintrag $M_{ij}$ = **Spitze** $|e_i|$ bei Befehl auf Achse $j$. Bei perfekter "
        "Entkopplung ist die Matrix **diagonal** — drei unabhängige SISO-Strecken.")

    def vmap(mode):
        M = np.zeros((3, 3))
        for col in range(3):
            c2 = dict(cfg); c2.update(control_on=False, decoupler=mode, noise_on=False,
                                      dist_type="keine", cmd_zone=col + 1, cmd_amp=1.0,
                                      cmd_t0=0.2, e0_um=(0, 0, 0), t_end=8.0)
            r = simulate(c2)
            M[:, col] = np.abs(r["E"]).max(axis=1) * 1e6      # Spitzenwerte je Feld
        return M

    names = {"ohne": "ohne", "laufzeit": "dynamisch (Washout)"}
    cde = st.columns(2)
    for col, mode in zip(cde, ["ohne", "laufzeit"]):
        M = vmap(mode)
        off = np.abs(M - np.diag(np.diag(M))).max()
        with col:
            st.markdown(f"**{names[mode]}**")
            st.dataframe(np.round(M, 0), use_container_width=True)
            st.metric("max. Querkopplung [µm]", f"{off:.0f}",
                      help="0 = perfekt entkoppelt. dynamisch (Washout) trifft die Totzeit → ~0.")

    st.divider()
    st.subheader("Zeitverlauf: Befehl nur auf Achse 1 — reagieren die Nachbarn?")
    cmode = st.radio("Entkoppler", ["ohne", "laufzeit"], index=1, horizontal=True,
                     format_func=lambda m: {"ohne":"ohne","laufzeit":"dynamisch (Washout)"}[m],
                     key="dec_time_mode")
    c2 = dict(cfg); c2.update(control_on=False, decoupler=cmode, noise_on=False,
                              dist_type="keine", cmd_zone=1, cmd_amp=1.0, cmd_t0=0.3,
                              e0_um=(0, 0, 0), t_end=8.0)
    r = simulate(c2)
    figd = go.Figure()
    for j in range(3):
        figd.add_trace(go.Scatter(x=r["t"], y=r["E"][j]*1e6, mode="lines", name=f"e{j+1}",
                       line=dict(color=COL_E[j], width=2.6)))
    figd.add_hline(y=0, line_color="#888", line_dash="dot")
    figd.update_layout(template="plotly_white", height=380, hovermode="x unified",
                       xaxis_title="t [s]", yaxis_title="e_j [µm]",
                       title=f"Entkoppler = {names[cmode]}: e₂ erst nach τ, e₃ nach 2τ — klein ⇒ gute Entkopplung",
                       legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(figd, use_container_width=True)
    st.caption("Achse-1-Befehl rampt $e_1$ (Integrator). **ohne**: $e_2,e_3$ rampen mit (volle Kaskade, "
               "totzeitversetzt). **dynamisch (Washout)**: Nachbar-Befehle totzeitrichtig verzögert "
               "⇒ $e_2\\equiv e_3\\equiv 0$ (exakt).")

# ====================  TAB 3: Washout-Theorie  ===================================
with tab_wo:
    st.info("**Einordnung:** Das Haupt-Cockpit nutzt das **Integrator-+-Totzeit-Modell** mit "
            "**konstantem κ** (Standard-Registerregelung). Dieser Tab zeigt die feinere Sicht: κ ist in "
            "Wahrheit nur das **Zeitmittel** eines frequenzabhängigen **Washouts** $W(s)$ — relevant, wenn "
            "man die Kopplung über das ganze Frequenzband exakt kompensieren will.")
    st.subheader("Die Kopplung ist ein Washout (Hochpass)")
    st.markdown(
        r"""Die Kopplung zwischen benachbarten Feldern ist **kein konstanter Faktor** $\kappa$, sondern
ein **frequenzabhängiges Hochpassglied**:
$$W(s)=\frac{\tau_w\,s}{\tau_w\,s+1},\qquad W(0)=0,\ W(\infty)=1,\ |W(j/T_t)|\approx0{,}71\approx\kappa.$$
$\kappa = 1-e^{-T_t/\tau_w}$ ist nur das **Zeitmittel** der wahren Kopplung über eine Totzeit.""")
    tau_w = L / v0
    Tt = tau_w
    kap = 1 - np.exp(-1)
    w = np.logspace(-1.5, 2.5, 500)
    magW = np.abs(1j*w*tau_w / (1 + 1j*w*tau_w))
    w_Tt = 1.0 / Tt
    fig1 = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                         subplot_titles=("Frequenzgang |W(jω)| — Hochpass",
                                         "Sprungantwort des Koppelpfads −e^(−t/τw)"))
    fig1.add_trace(go.Scatter(x=w, y=magW, mode="lines", line=dict(color="#117A65", width=3),
                   name="|W|"), row=1, col=1)
    # (Subplot (1,1): x=log-Achse -> vline-x als log10; hline auf linearer y-Achse)
    fig1.add_shape(type="line", xref="x domain", yref="y", x0=0, x1=1, y0=kap, y1=kap,
                   line=dict(color="#8E44AD", dash="dash", width=1.5))
    fig1.add_annotation(xref="x domain", yref="y", x=1.0, y=kap, text=f"κ={kap:.2f}", showarrow=False,
                        font=dict(color="#8E44AD", size=11), xanchor="right", yanchor="bottom")
    fig1.add_shape(type="line", xref="x", yref="y domain", x0=np.log10(w_Tt), x1=np.log10(w_Tt),
                   y0=0, y1=1, line=dict(color="#bbb", dash="dot", width=1))
    fig1.add_annotation(xref="x", yref="y domain", x=np.log10(w_Tt), y=1.0, text="ω=1/Tt", showarrow=False,
                        font=dict(color="#888", size=11), xanchor="left", yanchor="top")
    fig1.update_xaxes(type="log", title_text="ω [rad/s]", row=1, col=1)
    fig1.update_yaxes(title_text="|W|", range=[0, 1.05], row=1, col=1)
    ts = np.linspace(0, 4*tau_w, 300)
    fig1.add_trace(go.Scatter(x=ts, y=-np.exp(-ts/tau_w), mode="lines",
                   line=dict(color="#117A65", width=3), name="wahr −e^(−t/τw)"), row=1, col=2)
    fig1.add_trace(go.Scatter(x=ts, y=-kap*np.ones_like(ts), mode="lines",
                   line=dict(color="#8E44AD", width=2.5, dash="dash"), name="Modell −κ"), row=1, col=2)
    fig1.update_xaxes(title_text="t [s]", row=1, col=2)
    fig1.update_yaxes(title_text="Kopplung", range=[-1.05, 0.05], row=1, col=2)
    fig1.update_layout(template="plotly_white", height=380, legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig1, use_container_width=True)

    st.divider()
    st.subheader("Der Washout hält das Folgefeld ruhig — bei jeder Korrekturgeschwindigkeit")
    st.markdown(
        "Werk 1 fährt eine **200-µm-Korrektur**, Feld 2 ist PI-geregelt. Stelle die Korrekturdauer "
        "von langsam (≫Tt) bis schnell (∼Tt) ein und vergleiche **ohne Entkopplung** mit dem **Washout**:")
    Tc = st.slider("Korrekturdauer Tc [s]", 0.2, 4.0, 3.0, 0.1, key="wo_tc")
    # Mini-Sim: Folgefeld e2 bei 200um-Korrektur v1 (raised cosine), Feld2 PI
    def follow(Tc, mode):
        dt2 = 5e-4; tw = L/v0; Ttf = tw; n = int(8/dt2)+1
        tt = np.linspace(0, 8, n); a = np.exp(-dt2/tw)
        v1 = np.zeros(n); m = (tt >= 0.5) & (tt < 0.5+Tc)
        v1[m] = (200e-6/Tc)*(1-np.cos(2*np.pi*(tt[m]-0.5)/Tc))
        # kontinuierlicher Washout fuer die Kopplung
        lp = 0.0; Wv1 = np.zeros(n)
        for i in range(n):
            lp = a*lp + (1-a)*v1[i]; Wv1[i] = v1[i]-lp
        inj = {"ohne": 0*v1, "washout": Wv1}[mode]
        wc_f = 2.0; Kp, Ti = pi_design(wc_f, 50, Ttf)          # bei grosser Totzeit ωc absenken, bis auslegbar
        while Kp is None and wc_f > 0.2:
            wc_f *= 0.8; Kp, Ti = pi_design(wc_f, 50, Ttf)
        if Kp is None:
            Kp, Ti = 0.2, 5.0
        Nd = int(round(Ttf/dt2))
        e2 = np.zeros(n); I = 0.0; u2 = np.zeros(n)
        for i in range(n):
            I += e2[i]*dt2; vv = -Kp*(e2[i]+I/Ti); u2[i] = vv+inj[i]
            if i+1 < n:
                ud = u2[i-Nd] if i-Nd >= 0 else 0.0
                wd = Wv1[i-Nd] if i-Nd >= 0 else 0.0
                e2[i+1] = e2[i] + (ud-wd)*dt2
        return tt, e2
    figf = go.Figure()
    for mode, col in zip(["ohne", "washout"], ["#C0392B", "#117A65"]):
        tt, e2 = follow(Tc, mode)
        pk = e2[np.argmax(np.abs(e2))]*1e6
        figf.add_trace(go.Scatter(x=tt, y=e2*1e6, mode="lines", name=f"{mode} (Spitze {pk:+.0f}µm)",
                       line=dict(color=col, width=2.6)))
    figf.add_hline(y=0, line_color="#888", line_dash="dot")
    figf.update_layout(template="plotly_white", height=380, hovermode="x unified",
                       xaxis_title="t [s]", yaxis_title="Folgefeld e₂ [µm]",
                       title=f"Korrekturdauer Tc={Tc:.1f}s — Washout hält e₂≈0 (totzeitrichtig), ohne Entkopplung driftet das Folgefeld",
                       legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(figf, use_container_width=True)

# ====================  TAB 4: Theorie & Hilfe  ===================================
with tab_help:
    st.markdown(r"""
## Worum geht es?

**Register** = passgenaue Lage der Druckbilder mehrerer Werke. Ein **Registerfehler** $e_i$ ist die
Längsverschiebung zwischen Druckbild $i$ und $i{+}1$. Bei **4 Druckwerken** gibt es **3 Spans** und
damit **3 Registerfehler** $e_1, e_2, e_3$, jeder über eine eigene Servoachse $u_i$ stellbar.

### 1) Die Strecke — Integrator + Totzeit + Kaskade
Das Register ist die **Phasendifferenz** der Druckbilder und damit ein **Integral** der relativen
Geschwindigkeit. Mit der Zylinderphase $\varphi_k=\int u_k\,dt$:
$$e_j(t) = \varphi_{j+1}(t) - \varphi_j(t-\tau) + \kappa\,e_{j-1}(t-\tau),\qquad \tau=\tfrac{L}{v}.$$
- **Integrator:** ein Geschwindigkeits**sprung** lässt $e$ **rampen** (kein konstanter Endwert!).
- **Totzeit $\tau=L/v$:** die Korrektur eines Werks erreicht den Sensor des nächsten erst, nachdem die
  Bahn um $L$ gelaufen ist. Darum reagiert $e_1$ **sofort**, $e_2$ erst nach $\tau$, $e_3$ nach $2\tau$.
- **Kaskade über alle Zonen:** der Term $\kappa\,e_{j-1}(t-\tau)$ trägt die Störung stromabwärts —
  Achse 1 erreicht auch $e_3$ (verzögert).

### 2) Warum Totzeit alles bestimmt
Die Korrektur wirkt erst nach $\tau$. Das begrenzt die Regelbandbreite auf $\omega_c\tau \lesssim 0{,}5$.

**Totzeit τ und Reglertakt T_s sind zwei verschiedene Größen:**
- $\tau = L/v$ folgt aus der **Spanlänge** $L$ (freier Bahnweg zwischen den Druckwerken) — die
  Transport-Totzeit, welche die erreichbare Bandbreite begrenzt.
- $T_s = L_R/v$ folgt aus der **Rapportlänge** $L_R = \pi D$ (Umfang der Druckwalze, 1 Marke je Umdrehung) —
  der Abtast-/Stelltakt des Reglers (Zero-Order-Hold).

$L$ und $D$ sind links getrennt einstellbar, daher können $\tau$ und $T_s$ **unabhängig** sein. Ist die
Druckwalze klein ($L_R \ll L$), taktet der Regler viel schneller als die Totzeit ($T_s \ll \tau$); ist sie
groß, kann $T_s > \tau$ werden — dann wirkt der grobe ZOH-Takt selbst wie eine zusätzliche Verzögerung.

### 3) Zeitdiskreter Regler — PI, Smith-Prädiktor, Kalman-Störbeobachter
**PI (rapportgetaktet):** rechnet **einmal je Druckmarke** (alle $L_R$ Bahnlänge) und hält den Stellwert
(**Zero-Order-Hold**). Zykluszeit $T_s = L_R/v$ — drehzahlabhängig. Die Totzeit begrenzt die Bandbreite:
der PI schafft den Phasenrand nur, solange $\varphi_R + \omega_c\tau < 90°$.

**Smith-Prädiktor (PDF Kap. 11):** stellt dem Regler ein **verzögerungsfreies Modellbild** zur Seite.
Mit dem Modell-Integrator $y_m=\int u_{fb}$ ist der prädizierte Fehler
$$\hat e(t)=e(t)+\big(y_m(t)-y_m(t-T_t)\big).$$
Der **P-Anteil** wirkt auf $\hat e$, der **I-Anteil** auf dem **echten** $e$ (integrierfähige Variante →
kein stationärer Offset). Ausgelegt wird auf dem totzeitfreien Integrator als PT2:
$K_p=2\zeta\omega_n$, $T_i=2\zeta/\omega_n$. So **rechnet der Smith-PI die Totzeit aus dem Nenner heraus**
und stellt zwischen den Marken über die Prädiktion fein nach → höhere Bandbreite, **deutlich schnelleres
Ausregeln**. Was er **nicht** kann: den ersten Ausschlag $\approx d\cdot T_t$ verhindern (die Störung
wirkt stromabwärts des Aktors — physikalische Grenze). $T_t=L/v$ wird drehzahlgeführt ($\omega_n\delta\lesssim0{,}3$).

**Kalman-Störbeobachter (DOB) — I-Anteil durch Schätzung ersetzt:** statt den Fehler aufzuintegrieren
(I-Anteil), wird die unbekannte **Störgeschwindigkeit** $d$ mit einem **Kalman-Filter** aus einem um den
Störzustand **augmentierten Modell** geschätzt und **vorgesteuert**. Je Kanal (Abtastung $T_s$):
$$x=\begin{bmatrix}e\\ d\end{bmatrix},\quad
x_{k+1}=\underbrace{\begin{bmatrix}1&T_s\\0&1\end{bmatrix}}_{A}x_k+\underbrace{\begin{bmatrix}T_s\\0\end{bmatrix}}_{B}u_k+w_k,
\quad y_k=\begin{bmatrix}1&0\end{bmatrix}x_k+v_k.$$
Das Filter liefert $\hat e$ (**entrauschtes** $e$) und $\hat d$ (Störschätzung). Der Regler ist ein reiner
**P-Regler auf $\hat e$ plus Störkompensation**:
$$u=-K_p\,\hat e\;-\;\hat d.$$
Weil $\hat d\!\to\!d$ konvergiert, ist der **stationäre Fehler Null** — wie beim I-Anteil, aber **ohne
dessen Phasenverzug** (mehr Dämpfung/Robustheit). Der Regelknopf $\lambda$ skaliert das Prozessrauschen
$q_d$: klein = **glatt/träge** Schätzung, groß = **schnell**, aber rauschempfindlicher (≈Deadbeat ab
$\lambda\!\approx\!3$). Für $e_1$ ist das Modell **exakt** (reiner Integrator ohne Totzeit); für $e_2,e_3$
verursacht die Transport-Totzeit einen kleinen Schätzverzug, der **stationär verschwindet**.

*Warum P und kein D-Anteil?* Die Strecke des Beobachtermodells ist ein **reiner Integrator (1. Ordnung)** —
dort gibt es **nichts zu dämpfen**, ein D-Anteil änderte nur die effektive Zeitkonstante. Gegen die **echte
Transport-Totzeit** von $e_2,e_3$ wäre Phasenvorhalt zwar erwünscht, doch die **rapportgetaktete** Ableitung
(nur ein grober Abtastschritt $T_s$ über 1–2 Totzeit-Takte) wirkt hier **destabilisierend** statt stabilisierend.
Die Stärke des DOB liegt in der **Vorsteuerung**, nicht im Vorhalt: **reiner P + DOB** ist die richtige Form.
Wer echte Totzeitkompensation *und* Störunterdrückung will, kombiniert den Störbeobachter besser mit dem
**Smith-Prädiktor** (Modell-Prädiktion statt Ableitung).

### 4) Entkopplung
$$\mathbf u = \mathbf D\,\mathbf v.$$
- **dynamisch (Washout):** schaltet die Nachbar-Befehle **totzeitrichtig** verzögert auf
  ($\tau$ bzw. $2\tau$) → **exakt** entkoppelt, die Anlage zerfällt in **drei unabhängige SISO-Strecken**.
- *(Feinheit, Tab «Washout-Theorie»):* $\kappa$ ist nur das Zeitmittel eines frequenzabhängigen
  Hochpasses $W(s)$ — die exakte Frequenzkompensation ersetzt $\kappa$ durch $W(s)$.

### 5) Störung & Rauschen
- **Sprung** (plötzliche Geschwindigkeitsänderung) oder **Impuls** (kurzer Stoß) auf eine Zone — wirkt
  wie ein Stell-$\Delta v$, der Integrator macht daraus Rampe bzw. bleibenden Versatz.
- **Prozessrauschen**: breitbandiges Geschwindigkeitsrauschen (Bahnflattern, Exzentrizität).

### 6) Hochlauf (Tab «🚀 Hochlauf-Vergleich»)
Die **Bahngeschwindigkeit** (überall in **m/min**; intern $v[\text{m/s}]=v[\text{m/min}]/60$) rampt von
einem Start- auf einen **einstellbaren Endwert**. Beim Beschleunigen kann die **endliche Achs-Nachführung**
das Register nicht perfekt halten — modelliert als Störgeschwindigkeit proportional zur **Bahnbeschleunigung**:
$$d(t) = k\cdot\frac{dv}{dt}.$$
Während der Rampe ist $a=\dot v$ konstant → eine **konstante** Störung → der Integrator lässt $e$ aufsteigen,
bis der Regler ausgleicht; am Rampenende springt $a\to0$ (zweiter Ausschlag). Der Hochlauf läuft auf dem
**längenbasierten** Modell, sodass die Totzeit $\tau=L/v$ der Geschwindigkeit **live** folgt. Alle drei Regler
fahren denselben Hochlauf → direkter Vergleich (Spitze, RMS, Ausregelzeit; **Gewinner = kleinster RMS**).
Typisch: **Smith-PI** kleinste Spitze (Modell folgt der Totzeit), **Kalman-DOB** schnellste Ausregelung
(schätzt die konstante Beschleunigungsstörung und steuert sie vor), **PI** durch die Totzeit begrenzt.

---
**Bedienung:** Alles links in der Seitenleiste einstellen. Probiere:
1. *Entkoppler = ohne* + **Sprung** auf Zone 1, **PI aus** → $e_1$ rampt sofort, $e_2$ nach $\tau$,
   $e_3$ nach $2\tau$ (Integrator + Totzeit + Kaskade).
2. *Entkoppler = dynamisch (Washout)* + **Sollwert-Korrektur** auf Achse 1 → nur $e_1$ bewegt sich.
3. *PI aktiv* → der Fehler wird ausgeregelt; ZOH-Treppen zeigen den diskreten Takt.
4. *Bahngeschwindigkeit* erhöhen → $T_s$ und $\tau$ sinken (dichtere Treppen), Regelgüte pro Länge bleibt.
5. *Prozessrauschen EIN* → der PI kämpft gegen die Streuung.
6. *Reglertyp = Smith-PI* + Sprungstörung → vergleiche die Ausregelzeit mit dem reinen PI (viel schneller).
7. *Reglertyp = Kalman-DOB* + **Sprung** → das Zusatzdiagramm zeigt, wie $\hat d$ an die wahre Störung
   heranläuft; der stationäre Fehler geht auf Null **ohne** I-Anteil. Mit $\lambda$ Reaktion vs. Ruhe abwägen.
8. *Tab «🚀 Hochlauf-Vergleich»* → **Endwert** der Bahngeschwindigkeit einstellen und sehen, welcher Regler
   den Hochlauf am besten hält (Gewinner = kleinster RMS). Rampenzeit klein ⇒ große Beschleunigung ⇒ größerer Fehler.

**Tab «📡 Live-Betrieb»:** fortwährende Echtzeit-Simulation wie an der echten Anlage — **Start/Pause**,
Liniengeschwindigkeit (m/min), Regler (PI/Smith/Kalman-DOB) und Entkoppler **im Lauf** verstellen, Störungen
per Knopf einbringen und das Langzeitverhalten beobachten (bei Kalman-DOB zeigt die Kachel die Störschätzung $\hat d$).

Modellbasis und Herleitungen: Notebook `registercontrol.ipynb` (Kap. 7–9), Smith-Prädiktor: PDF Kap. 11,
Kalman-Störbeobachter (augmentierter Zustand / ESO): Standard-Regelungstechnik.
""")
