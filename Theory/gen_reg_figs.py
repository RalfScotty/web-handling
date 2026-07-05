#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Echte Regelkreis-Simulationen fuer die Registerregelung (7 Figuren)."""
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ---------- Dokumentstil ----------
PRIM = "#1F4E79"   # primary dark blue
ACC  = "#C0392B"   # accent red
GRY  = "#595959"   # gray60
SOFT = "#EAF0F6"   # soft blue
SAGE = "#4E7E5A"   # third colour for 3rd traces

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.edgecolor": GRY,
    "axes.labelcolor": "#222222",
    "axes.titlecolor": PRIM,
    "xtick.color": GRY, "ytick.color": GRY,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.8,
    "legend.frameon": False,
    "figure.dpi": 130,
})

def styleax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color="#d9d9d9", lw=0.6, alpha=0.9)
    ax.set_axisbelow(True)

def wlegend(ax, handles=None, labels=None, fontsize=8, loc="upper right"):
    """Einheitliche Legende: weisse, opake Box oben rechts, einspaltig."""
    if handles is not None:
        leg = ax.legend(handles, labels, loc=loc, ncol=1, frameon=True,
                        framealpha=1.0, fancybox=False, facecolor="white",
                        edgecolor="#bdbdbd", fontsize=fontsize,
                        borderpad=0.5, labelspacing=0.5, handlelength=1.6)
    else:
        leg = ax.legend(loc=loc, ncol=1, frameon=True, framealpha=1.0,
                        fancybox=False, facecolor="white", edgecolor="#bdbdbd",
                        fontsize=fontsize, borderpad=0.5, labelspacing=0.5,
                        handlelength=1.6)
    leg.get_frame().set_linewidth(0.7)
    leg.set_zorder(20)
    return leg

# ---------- gemeinsame Parameter (aus dem Dokument) ----------
Tt   = 0.25          # Totzeit L/v  [s]
v    = 2.0           # Bahngeschw.  [m/s]
frev = 2.55          # Umlauffreq.  [Hz]
wrev = 2*np.pi*frev  # ~16 rad/s
Trev = 1.0/frev      # ~0.392 s
kappa= 0.6
tol  = 50e-6         # +-50 um

# PI-Auslegung (wc=2, phiR=50 deg) -> Ti=2.49, Kp=1.96 (Reglerkern)
# fuer den reinen PI im Sprungversuch leicht straffer (omega_c am oberen Rand)
Kp_pi, Ti_pi = 1.96, 2.49
Kp_pi_step, Ti_pi_step = 2.7, 1.9
# Smith darf aggressiver (Totzeit kompensiert)
Kp_sm, Ti_sm = 6.2, 0.85

dt = 5e-4
def nsteps(T): return int(round(T/dt))
def dlag(): return int(round(Tt/dt))

# ============================================================
# I-Tt-Strecke:  de/dt = d(t) - u(t-Tt)
# PI :   u = Kp e + (Kp/Ti) Int e
# Smith: ê = e - Int_{t-Tt}^t u ;  u = Kp ê + (Kp/Ti) Int e
# ============================================================
def sim_loop(T, dfun, Kp, Ti, smith=False, e0=0.0):
    N = nsteps(T); L = dlag()
    t = np.arange(N)*dt
    e = np.zeros(N); u = np.zeros(N); I = 0.0
    ubuf = np.zeros(N)
    for k in range(N):
        # plant update
        ud = u[k-L] if k-L >= 0 else 0.0
        de = dfun(t[k]) - ud
        e[k] = (e[k-1] if k>0 else e0) + de*dt
        # controller
        I += e[k]*dt
        if smith:
            pend = np.sum(u[max(0,k-L):k])*dt   # Int_{t-Tt}^t u
            ehat = e[k] - pend
            u[k] = Kp*ehat + (Kp/Ti)*I
        else:
            u[k] = Kp*e[k] + (Kp/Ti)*I
    return t, e, u

def settle_time(t, e, band, t0):
    """letzter Zeitpunkt, ab dem |e|<band dauerhaft bleibt, gemessen ab t0."""
    idx = np.where(np.abs(e) > band)[0]
    if len(idx)==0: return t0
    return t[idx[-1]] - t0

# ============================================================
# FIG 1: fig_smith  -- Sprungstoerung PI vs Smith-PI
# ============================================================
def fig_smith():
    T=5.0; t0=0.5; d=0.8e-3
    dfun = lambda tt: d if tt>=t0 else 0.0
    t, e_pi, _ = sim_loop(T, dfun, Kp_pi_step, Ti_pi_step, smith=False)
    _, e_sm, _ = sim_loop(T, dfun, Kp_sm, Ti_sm, smith=True)
    fig, ax = plt.subplots(figsize=(7.0,3.1))
    styleax(ax)
    ax.axhspan(-tol*1e6, tol*1e6, color=SOFT, zorder=0, label=r"Toleranz $\pm50\,\mu$m")
    ax.axhline(0, color=GRY, lw=0.7)
    ax.plot(t, e_pi*1e6, color=GRY, ls="--", label="reiner PI")
    ax.plot(t, e_sm*1e6, color=PRIM, label="Smith-PI")
    # unvermeidbarer Totzeit-Ausschlag
    peak = d*Tt*1e6
    ax.annotate(r"unvermeidbar $\approx d\,T_\mathrm{t}$",
                xy=(t0+Tt, peak), xytext=(1.4, peak+18),
                color=ACC, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=ACC, lw=1.0))
    ax.axvline(t0, color=ACC, lw=0.8, ls=":")
    ax.text(t0+0.02, ax.get_ylim()[1]*0.02-2, r"Störung $t=0{,}5\,$s",
            color=ACC, fontsize=8, va="bottom")
    ts_pi = settle_time(t, e_pi, tol, t0); ts_sm = settle_time(t, e_sm, tol, t0)
    ax.set_xlabel("Zeit  $t$  [s]"); ax.set_ylabel(r"Registerfehler $e$  [$\mu$m]")
    ax.set_xlim(0,T); wlegend(ax, fontsize=8.5)
    ax.set_title(f"Sprungstörung 0,8 mm/s  –  Ausregelzeit: Smith $\\approx${ts_sm:.1f} s, PI $\\approx${ts_pi:.1f} s",
                 fontsize=9.5, loc="left")
    fig.tight_layout(); fig.savefig("fig_smith.pdf"); plt.close(fig)
    print(f"  fig_smith: peak~{peak:.0f}um  ts_smith={ts_sm:.2f}  ts_pi={ts_pi:.2f}")

# ============================================================
# FIG 2: fig_cascade -- Stromabwaerts-Fortpflanzung (3 Felder, Smith)
# de1 = d - u1d ; de2 = k*u1d - u2d ; de3 = k*u2d - u3d
# ============================================================
def fig_cascade():
    T=6.0; t0=0.5; d=0.8e-3
    N=nsteps(T); L=dlag(); t=np.arange(N)*dt
    # Stoerung pflanzt sich stromabwaerts fort: d_{i+1}(t)=kappa*d_i(t-Tt)
    # jedes Feld eigener Smith-PI-Kreis
    e=np.zeros((3,N)); u=np.zeros((3,N)); I=np.zeros(3)
    Ld=L
    def dext(field, k):
        # field 0,1,2 -> Verzoegerung field*Tt, Daempfung kappa^field
        kk=k-field*Ld
        if kk< int(t0/dt): return 0.0
        return d*(kappa**field)
    for k in range(N):
        for i in range(3):
            ud=u[i,k-L] if k-L>=0 else 0.0
            de=dext(i,k)-ud
            e[i,k]=(e[i,k-1] if k>0 else 0.0)+de*dt
            I[i]+=e[i,k]*dt
            pend=np.sum(u[i,max(0,k-L):k])*dt
            ehat=e[i,k]-pend
            u[i,k]=Kp_sm*ehat + (Kp_sm/Ti_sm)*I[i]
    fig, ax = plt.subplots(figsize=(7.0,3.0)); styleax(ax)
    ax.axhspan(-tol*1e6, tol*1e6, color=SOFT, zorder=0)
    ax.axhline(0, color=GRY, lw=0.7)
    cols=[PRIM,ACC,SAGE]
    for i in range(3):
        ax.plot(t, e[i]*1e6, color=cols[i], label=fr"$e_{i+1}$  (Feld {i+1})")
    ax.set_xlabel("Zeit  $t$  [s]"); ax.set_ylabel(r"Registerfehler  [$\mu$m]")
    ax.set_xlim(0,T); wlegend(ax, fontsize=8.5)
    ax.set_title(r"Jeder Folgefehler zeitversetzt ($T_\mathrm{t}$) und um $\kappa=0{,}6$ gedämpft",
                 fontsize=9.5, loc="left")
    fig.tight_layout(); fig.savefig("fig_cascade.pdf"); plt.close(fig)
    print("  fig_cascade: peaks um =", [f"{np.max(np.abs(e[i]))*1e6:.0f}" for i in range(3)])

# ============================================================
# ILC: periodische (zylindersynchrone) Stoerung bei f_rev
# d(t)=A sin(wrev t); Feedback (|S|~1) kann nicht; ILC lernt u_ff(tau)
# ============================================================
def ilc_run():
    A = 1.3e-3                      # Stoeramplitude [m/s]
    Tend = 6*Trev
    N=nsteps(Tend); L=dlag(); t=np.arange(N)*dt
    M=int(round(Trev/dt))           # Punkte je Umlauf
    # D-Typ-Lerngain (dimensionslos, Kontraktionsfaktor 1-gamma_d je Umlauf)
    gamma_d=0.5
    uff=np.zeros(M)                  # gelerntes Profil ueber 1 Umlauf
    niter=7
    peaks=[]; e_first=None; e_last=None
    for it in range(niter):
        e=np.zeros(N); u=np.zeros(N); I=0.0
        for k in range(N):
            ud=u[k-L] if k-L>=0 else 0.0
            d=A*np.sin(wrev*t[k])
            e[k]=(e[k-1] if k>0 else 0.0) + (d-ud)*dt
            I+=e[k]*dt
            ph=k % M
            u[k]=Kp_pi*e[k] + (Kp_pi/Ti_pi)*I + uff[ph]
        seg=e[-M:]                          # eingeschwungener letzter Umlauf
        peaks.append(np.max(np.abs(seg)))
        if it==0:
            e_first=e.copy()
        e_last=e.copy()
        # D-Typ-Update (dokumentiertes Gesetz): uff <- uff + gamma_d * edot(tau+Tt)
        eseg=e[-M:]
        deseg=(np.roll(eseg,-1)-np.roll(eseg,1))/(2*dt)   # zyklische Ableitung
        deadv=np.roll(deseg, -L)             # Totzeit-Vorhalt m = L
        uff = uff + gamma_d*deadv
        # nullphasiges Q-Filter (zyklischer MA vor- und rueckwaerts)
        w=max(3, M//24)
        ker=np.ones(w)/w
        def cconv(x):
            return np.real(np.fft.ifft(np.fft.fft(x)*np.fft.fft(ker,len(x))))
        uff=cconv(cconv(uff)[::-1])[::-1]
    return t, M, L, np.array(peaks), e_first, e_last, uff, A

def fig_ilc_time():
    t,M,L,peaks,ef,el,uff,A = ilc_run()
    fig, ax = plt.subplots(figsize=(7.0,2.7)); styleax(ax)
    ax.axhspan(-tol*1e6, tol*1e6, color=SOFT, zorder=0, label=r"Toleranz $\pm50\,\mu$m")
    ax.axhline(0,color=GRY,lw=0.7)
    ax.plot(t, ef*1e6, color=GRY, ls="--", label="ohne ILC (nur Feedback)")
    ax.plot(t, el*1e6, color=PRIM, label="mit gelernter ILC")
    ax.set_xlabel("Zeit  $t$  [s]"); ax.set_ylabel(r"$e_1$  [$\mu$m]")
    ax.set_xlim(0,t[-1]); wlegend(ax, fontsize=8)
    ax.set_title(r"Zylindersynchrone Störung bei $f_\mathrm{rev}=2{,}55\,$Hz $\gg \omega_c$",
                 fontsize=9.5, loc="left")
    fig.tight_layout(); fig.savefig("fig_ilc_time.pdf"); plt.close(fig)
    print(f"  fig_ilc_time: e ohne={np.max(np.abs(ef[-M:]))*1e6:.0f}um  mit={np.max(np.abs(el[-M:]))*1e6:.0f}um")
    return peaks, uff, A, M

def fig_ilc_conv(peaks, uff, A, M):
    fig, (a1,a2) = plt.subplots(1,2, figsize=(7.0,2.7)); 
    styleax(a1); styleax(a2)
    it=np.arange(len(peaks))
    a1.plot(it, peaks*1e6, "o-", color=PRIM, ms=5)
    a1.axhline(tol*1e6, color=ACC, ls="--", lw=1.0)
    a1.text(len(peaks)-1, tol*1e6+3, r"Toleranz $50\,\mu$m", color=ACC,
            ha="right", fontsize=8)
    a1.set_xlabel("Lerndurchlauf  $k$"); a1.set_ylabel(r"Spitzenfehler  [$\mu$m]")
    a1.set_title("Monotone Konvergenz", fontsize=9.5, loc="left")
    a1.xaxis.set_major_locator(MultipleLocator(1))
    # gelerntes Profil ueber 1 Umlauf
    tau=np.arange(M)*dt
    a2.axhline(0,color=GRY,lw=0.7)
    a2.plot(tau, uff*1e3, color=PRIM, label=r"gelernt $u_{\mathrm{ff},1}(\tau)$")
    a2.plot(tau, A*np.sin(wrev*(tau+Tt))*1e3, color=GRY, ls=":", label="ideal (Gegenstörung)")
    a2.set_xlabel(r"Umlaufzeit  $\tau$  [s]")
    a2.set_ylabel(r"$u_{\mathrm{ff}}$  [mm/s]")
    a2.set_title("Gelerntes Vorsteuerprofil", fontsize=9.5, loc="left")
    wlegend(a2, fontsize=8)
    a2.text(0.02, 0.92, r"$\hat A\approx1{,}3\,$mm/s", transform=a2.transAxes,
            fontsize=8.5, color=PRIM, va="top")
    fig.tight_layout(); fig.savefig("fig_ilc_conv.pdf"); plt.close(fig)
    print(f"  fig_ilc_conv: uff_amp={np.max(np.abs(uff))*1e3:.2f}mm/s  peaks_um={[f'{p*1e6:.0f}' for p in peaks]}")

# ============================================================
# FIG 5: fig_2dof -- 50um-Offset, 2-DOF vs PI-only vs Fehlbedienung
# ============================================================
def smoothstep(t, t0, dur, x0, x1):
    x=np.clip((t-t0)/dur,0,1); s=3*x**2-2*x**3
    return x0+(x1-x0)*s
def smoothstep_dot(t, t0, dur, x0, x1):
    x=np.clip((t-t0)/dur,0,1); sd=(6*x-6*x**2)/dur
    sd=np.where((t>=t0)&(t<=t0+dur), sd, 0.0)
    return (x1-x0)*sd

def fig_2dof():
    T=7.0; N=nsteps(T); L=dlag(); t=np.arange(N)*dt
    e0=50e-6                  # Anfangsoffset
    tcorr0, dur = 0.5, 1.5    # Korrekturtrajektorie 50->0 um
    tdist=3.5; ddist=0.12e-3   # Zugstoerung (klein, wird ausgeregelt)
    r   = smoothstep(t, tcorr0, dur, e0, 0.0)
    rdot= smoothstep_dot(t, tcorr0, dur, e0, 0.0)
    dfun = np.where(t>=tdist, ddist, 0.0)

    # --- Fall B: korrektes 2-DOF ---  u=v_ff+v_fb, v_ff=rdot(t+Tt), v_fb=PI(e-r)
    def run(mode):
        e=np.zeros(N); u=np.zeros(N); I=0.0; vff=np.zeros(N); vfb=np.zeros(N)
        for k in range(N):
            ud=u[k-L] if k-L>=0 else 0.0
            e[k]=(e[k-1] if k>0 else e0)+(dfun[k]-ud)*dt
            # Vorsteuerung: Modellinverse der I-Tt-Strecke -> rdot mit Totzeit-Vorhalt
            kff=k+L
            vff[k]= -rdot[kff] if (mode in ("B","C") and kff<N) else 0.0
            if mode=="B":
                err=e[k]-r[k]              # Trajektorienfehler
            elif mode=="C":
                err=e[k]                   # Fehlbedienung: PI auf rohem e
            else:                          # A: nur PI auf rohem e, kein Sollprofil
                err=e[k]
            I+=err*dt
            vfb[k]=Kp_pi*err+(Kp_pi/Ti_pi)*I
            u[k]=vff[k]+vfb[k]
        return e,vff,vfb
    eB,vffB,vfbB = run("B")
    eA,_,_       = run("A")
    eC,_,_       = run("C")

    fig=plt.figure(figsize=(7.0,4.4))
    ax1=fig.add_axes([0.10,0.46,0.86,0.46]); styleax(ax1)
    ax2=fig.add_axes([0.10,0.10,0.86,0.26]); styleax(ax2)
    ax1.axhspan(-tol*1e6,tol*1e6,color=SOFT,zorder=0)
    ax1.axhline(0,color=GRY,lw=0.7)
    ax1.plot(t, r*1e6,  color=GRY, ls=":", label=r"Soll-Trajektorie $r(t)$")
    ax1.plot(t, eC*1e6, color=ACC, lw=1.4, label="(C) Fehlbedienung")
    ax1.plot(t, eA*1e6, color=GRY, lw=1.4, ls="--", label="(A) nur PI")
    ax1.plot(t, eB*1e6, color=PRIM, lw=2.0, label="(B) 2-DOF korrekt")
    ax1.axvline(tdist,color=ACC,lw=0.8,ls=":")
    ax1.text(tdist+0.05, 30, "Zugstörung", color=ACC, fontsize=8)
    ax1.annotate(r"Überschwingen $-40\,\mu$m", xy=(1.5,-34), xytext=(2.3,-46),
                 color=ACC, fontsize=8, arrowprops=dict(arrowstyle="->",color=ACC,lw=0.9))
    ax1.set_ylabel(r"Registerfehler $e$  [$\mu$m]")
    ax1.set_xlim(0,T); ax1.set_xticklabels([]); ax1.set_ylim(-55,70)
    wlegend(ax1, fontsize=8)
    ax1.set_title(r"2-DOF-Korrektur eines 50-$\mu$m-Offsets", fontsize=9.5, loc="left")
    # unten: Beitraege Fall B
    ax2.axhline(0,color=GRY,lw=0.7)
    ax2.plot(t, vffB*1e3, color=PRIM, label=r"$v_\mathrm{ff}$ (Vorsteuerung)")
    ax2.plot(t, vfbB*1e3, color=ACC,  label=r"$v_\mathrm{fb}$ (PI)")
    ax2.set_xlabel("Zeit  $t$  [s]"); ax2.set_ylabel("Stellanteil\n[mm/s]", fontsize=8.5)
    ax2.set_xlim(0,T); wlegend(ax2, fontsize=8)
    ax2.text(1.0, ax2.get_ylim()[1]*0.55, "nur $v_\\mathrm{ff}$", color=PRIM, fontsize=8, ha="center")
    ax2.text(4.5, ax2.get_ylim()[0]*0.55, "nur $v_\\mathrm{fb}$", color=ACC, fontsize=8, ha="center")
    fig.savefig("fig_2dof.pdf"); plt.close(fig)
    tr_err=np.max(np.abs((eB-r))[(t>tcorr0+dur)&(t<tdist)])*1e6
    print(f"  fig_2dof: trackingfehler(B)~{tr_err:.3f}um  min(C)={np.min(eC)*1e6:.0f}um")

# ============================================================
# Kalman: wahre Stoerung = langsame Drift + f_rev-Oszillation
# ohne Filter: Marke im Takt Trev gehalten (Treppe), +Tt verzoegert
# mit Filter: kontinuierliche Schaetzung, Korrektur an Marken
# ============================================================
def fig_kalman():
    T=4.0; N=nsteps(T); t=np.arange(N)*dt
    drift = 60e-6*np.tanh((t-1.0)/0.8)          # langsame Zugdrift
    osc   = 35e-6*np.sin(wrev*t)                 # zylindersynchron
    etrue = drift+osc
    M=int(round(Trev/dt)); L=dlag()
    # Markenmessung: nur alle Trev, +Tt verzoegert
    meas_t=[]; meas_e=[]
    held=np.zeros(N); est=np.zeros(N)
    xhat=0.0; bhat=0.0
    last=0.0
    for k in range(N):
        if k % M == 0 and k>0:
            src=k-L if k-L>=0 else 0
            mz=etrue[src]
            last=mz
            meas_t.append(t[k]); meas_e.append(mz)
            # Kalman-artige Korrektur des augmentierten Zustands (x=drift, b=bias-rate)
            innov=mz-xhat
            xhat=xhat+0.85*innov
            bhat=bhat+0.12*innov/Trev
        # praediktion zwischen Marken
        xhat=xhat+bhat*dt
        held[k]=last
        est[k]=xhat
    fig,(a1,a2)=plt.subplots(2,1,figsize=(7.0,4.0),sharex=True)
    styleax(a1); styleax(a2)
    a1.axhline(0,color=GRY,lw=0.7)
    a1.plot(t, etrue*1e6, color=GRY, lw=1.0, alpha=0.6, label="wahr $e(t)$")
    a1.step(t, held*1e6, where="post", color=ACC, label=r"gehaltene Marke (Takt $T_\mathrm{rev}$)")
    a1.set_ylabel(r"$e$  [$\mu$m]"); wlegend(a1, fontsize=8)
    a1.set_title("Ohne Filter: Treppe aus markengetakteter Messung", fontsize=9.5, loc="left")
    a2.axhline(0,color=GRY,lw=0.7)
    a2.plot(t, etrue*1e6, color=GRY, lw=1.0, alpha=0.6, label="wahr $e(t)$")
    a2.plot(t, est*1e6, color=PRIM, label=r"Kalman-Schätzung $\hat e(t)$")
    a2.plot(meas_t, np.array(meas_e)*1e6, "o", color=ACC, ms=4, label=r"Marken ($+T_\mathrm{t}$ verz.)")
    a2.set_xlabel("Zeit $t$ [s]"); a2.set_ylabel(r"$\hat e$  [$\mu$m]")
    wlegend(a2, fontsize=8)
    a2.set_title(r"Mit Kalman-Filter: zeitkontinuierliche Schätzung", fontsize=9.5, loc="left")
    a2.set_xlim(0,T)
    fig.tight_layout(); fig.savefig("fig_kalman.pdf"); plt.close(fig)
    print("  fig_kalman ok")

def fig_kalman2():
    T=8.0; N=nsteps(T); t=np.arange(N)*dt
    M=int(round(Trev/dt)); L=dlag()
    rng=np.random.default_rng(3)
    sw=6e-5; sig_m=8e-6                            # Zug-Random-Walk + Markenrauschen 8 um
    d_rw = np.cumsum(rng.normal(0, sw*np.sqrt(dt), N))
    osc_d = 0.08e-3*np.sin(wrev*t+0.9)             # zylindersynchron (Exzentrizitaet)
    dtrue = d_rw + osc_d
    Kp_h, Ti_h = 3.6, 1.3                          # hoeher verstaerkter PI (ZOH-Phase entfaellt)
    gE, gD = 0.6, 0.4
    def run(useKF):
        e=np.zeros(N); u=np.zeros(N); I=0.0; I_s=0.0
        ehat=np.zeros(N); dhat=0.0; ulast=0.0; dh=np.zeros(N)
        for k in range(N):
            ud=u[k-L] if k-L>=0 else 0.0
            e[k]=(e[k-1] if k>0 else 0.0)+(dtrue[k]-ud)*dt
            ehat[k]=(ehat[k-1] if k>0 else 0.0)+(dhat-ud)*dt
            if k % M==0 and k>0:
                src=k-L if k-L>=0 else 0
                meas=e[src]+rng.normal(0,sig_m)
                innov=meas-ehat[src]
                ehat[k]+=gE*innov; dhat+=gD*innov/Trev
                I_s+=meas*Trev; ulast=Kp_pi*meas+(Kp_pi/Ti_pi)*I_s
            dh[k]=dhat
            if useKF:
                I+=ehat[k]*dt
                u[k]=Kp_h*ehat[k]+(Kp_h/Ti_h)*I
            else:
                u[k]=ulast
        return e, dh
    e_raw,_   = run(False)
    e_kf,dhat = run(True)
    sel=slice(int(2.0/dt),N)
    rms_raw=np.sqrt(np.mean(e_raw[sel]**2))*1e6
    rms_kf =np.sqrt(np.mean(e_kf[sel]**2))*1e6
    fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,3.2))
    styleax(a1); styleax(a2)
    a1.axhspan(-tol*1e6,tol*1e6,color=SOFT,zorder=0)
    a1.axhline(0,color=GRY,lw=0.7)
    a1.set_ylim(-95,95)
    a1.plot(t, e_raw*1e6, color=GRY, ls="--", lw=1.2, label=f"ZOH-Marke (RMS {rms_raw:.0f}$\\,\\mu$m)")
    a1.plot(t, e_kf*1e6,  color=PRIM, lw=1.4, label=f"Kalman-Filter (RMS {rms_kf:.0f}$\\,\\mu$m)")
    a1.set_xlabel("Zeit $t$ [s]"); a1.set_ylabel(r"$e$ [$\mu$m]")
    a1.set_xlim(0,T); wlegend(a1, fontsize=8)
    a1.set_title(f"Regelguete: RMS um {100*(1-rms_kf/rms_raw):.0f}% reduziert", fontsize=9.5, loc="left")
    a2.axhline(0,color=GRY,lw=0.7)
    a2.plot(t, dtrue*1e3, color="#cccccc", lw=0.9, label="wahre Stoerung")
    a2.plot(t, d_rw*1e3, color=SAGE, lw=1.5, label="Zug-Drift (Random Walk)")
    a2.plot(t, dhat*1e3, color=PRIM, ls="--", lw=1.4, label=r"Schaetzung $\hat d$")
    a2.annotate(r"$f_\mathrm{rev}$ nicht erfasst" + "\n(Aliasing)",
                xy=(5.0, d_rw[int(5.0/dt)]*1e3+0.06), xytext=(1.6, 0.20),
                color=ACC, fontsize=8, arrowprops=dict(arrowstyle="->",color=ACC,lw=0.9))
    a2.set_xlabel("Zeit $t$ [s]"); a2.set_ylabel("Stoerung [mm/s]")
    a2.set_xlim(0,T); a2.set_ylim(-0.18,0.27); wlegend(a2, fontsize=7.3)
    a2.set_title("Beobachter schaetzt die langsame Drift", fontsize=9.5, loc="left")
    fig.tight_layout(); fig.savefig("fig_kalman2.pdf"); plt.close(fig)
    print(f"  fig_kalman2: RMS ZOH={rms_raw:.0f} KF={rms_kf:.0f} reduktion={100*(1-rms_kf/rms_raw):.0f}%")

if __name__=="__main__":
    print("Registerregelung-Figuren:")
    fig_smith()
    fig_cascade()
    pk,uff,A,M = fig_ilc_time()
    fig_ilc_conv(pk,uff,A,M)
    fig_2dof()
    fig_kalman()
    fig_kalman2()
    print("fertig.")

# ============================================================
# FIG 8: fig_decoupler -- statisch (kappa) vs dynamisch (Washout)
# Wahre Kopplung als Stoerung auf Feld 2:  d2(t) = W{u1}(t-Tt)
# Strecke (sim_loop-Konvention): edot2 = d2(t) - u2(t-Tt)
# Kompensation: u2 = SmithPI(e2) + comp,  comp in {0, kappa*u1, W{u1}}
# ============================================================
def fig_decoupler():
    def run(Tmove, mode):
        T=8.0; N=nsteps(T); t=np.arange(N)*dt; Lh=dlag()
        t0=0.5; amp=200e-6
        # Feld-1-Korrektur: Glockenpuls, Integral = 200 um
        u1 = smoothstep_dot(t, t0, Tmove, 0.0, amp)
        # Washout der Wahrheit und des Reglers (modellgleich)
        p=0.0; pc=0.0
        w_arr=np.zeros(N)
        e=np.zeros(N); u=np.zeros(N); I=0.0
        for k in range(N):
            p  += (u1[k]-p )*dt/Tt
            pc += (u1[k]-pc)*dt/Tt
            w_arr[k]=u1[k]-p
            d2 = w_arr[k-Lh] if k-Lh>=0 else 0.0      # Kopplungsstoerung (+Tt)
            ud = u[k-Lh] if k-Lh>=0 else 0.0
            e[k]=(e[k-1] if k>0 else 0.0)+(d2-ud)*dt
            I+=e[k]*dt
            if   mode=="none":   comp=0.0
            elif mode=="static": comp=kappa*u1[k]
            else:                comp=u1[k]-pc        # dynamisch: W{u1}
            u[k]=Kp_pi*e[k]+(Kp_pi/Ti_pi)*I + comp   # Standard-PI (80%-Fall)
        return t,e
    fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,3.0),sharey=True)
    for ax,Tm,ttl in [(a1,3.0,"langsame Korrektur (3 s $\\gg T_\\mathrm{t}$)"),
                      (a2,0.4,"schnelle Korrektur (0,4 s $\\sim T_\\mathrm{t}$)")]:
        styleax(ax)
        ax.axhspan(-tol*1e6,tol*1e6,color=SOFT,zorder=0)
        ax.axhline(0,color=GRY,lw=0.7)
        for mode,col,ls,lab in [("none",GRY,"--","ohne Entkoppler"),
                                 ("static",ACC,"-","statisch ($\\kappa=0{,}6$)"),
                                 ("dyn",PRIM,"-","dynamisch ($W(s)$)")]:
            t,e2=run(Tm,mode)
            ax.plot(t,e2*1e6,color=col,ls=ls,lw=1.8,label=lab)
        ax.set_xlabel("Zeit  $t$  [s]"); ax.set_xlim(0,8)
        ax.set_title(ttl,fontsize=9.5,loc="left")
    a1.set_ylabel("Folgefeld  $e_2$  [$\\mu$m]")
    wlegend(a1, fontsize=8)
    fig.tight_layout(); fig.savefig("fig_decoupler.pdf"); plt.close(fig)
    for Tm in (3.0,0.4):
        vals={}
        for mode in ("none","static","dyn"):
            _,e2=run(Tm,mode); vals[mode]=np.max(np.abs(e2))*1e6
        print(f"  fig_decoupler Tmove={Tm}: none={vals['none']:.0f} static={vals['static']:.0f} dyn={vals['dyn']:.1f} um")

# ============================================================
# FIG 9: fig_dist_decoupler -- Stoerung auf Achse 1: zwei Treffer
# ============================================================
def fig_dist_decoupler():
    def run(mode, T=8.0):
        N=nsteps(T); t=np.arange(N)*dt; Lh=dlag()
        d1=np.where(t>=0.5, 0.8e-3, 0.0)
        e1=np.zeros(N); u1=np.zeros(N); I1=0.0
        e2=np.zeros(N); u2=np.zeros(N); I2=0.0
        p_d=0.0; p_u=0.0; p_c=0.0; wbuf=np.zeros(N)
        for k in range(N):
            u1d=u1[k-Lh] if k-Lh>=0 else 0.0
            e1[k]=(e1[k-1] if k>0 else 0.0)+(d1[k]-u1d)*dt
            I1+=e1[k]*dt
            pend=np.sum(u1[max(0,k-Lh):k])*dt
            u1[k]=Kp_sm*(e1[k]-pend)+(Kp_sm/Ti_sm)*I1
            p_d+=(d1[k]-p_d)*dt/Tt; w_d=d1[k]-p_d      # W{d1}: durchlaufende Stoerung
            p_u+=(u1[k]-p_u)*dt/Tt; w_u=u1[k]-p_u      # W{u1}: Korrektur-Kopplung
            wbuf[k]=w_d+w_u                             # beide Treffer, gleiches Vorzeichen
            d2=wbuf[k-Lh] if k-Lh>=0 else 0.0
            u2d=u2[k-Lh] if k-Lh>=0 else 0.0
            e2[k]=(e2[k-1] if k>0 else 0.0)+(d2-u2d)*dt
            p_c+=(u1[k]-p_c)*dt/Tt; comp_w=u1[k]-p_c
            if   mode=="none":    comp=0.0
            elif mode=="washout": comp=comp_w           # kennt nur u1
            else:                 comp=comp_w+w_d       # + Stoer-FF (d1 bekannt/geschaetzt)
            I2+=e2[k]*dt
            u2[k]=Kp_pi*e2[k]+(Kp_pi/Ti_pi)*I2+comp
        return t,e1,e2
    fig,ax=plt.subplots(figsize=(7.0,3.2)); styleax(ax)
    ax.axhspan(-tol*1e6,tol*1e6,color=SOFT,zorder=0)
    ax.axhline(0,color=GRY,lw=0.7)
    t,e1,_=run("none")
    ax.plot(t,e1*1e6,color="#c9c9c9",lw=1.1,label=r"$e_1$ (Referenz, Smith-PI)")
    for mode,col,ls,lab in [("none",GRY,"--","$e_2$ ohne Entkoppler"),
                             ("washout",PRIM,"-","$e_2$ mit Washout $W(s)$"),
                             ("distff",SAGE,"-",r"$e_2$ mit $W(s)$ + Stör-FF ($\hat d_1$)")]:
        t,_,e2=run(mode)
        ax.plot(t,e2*1e6,color=col,ls=ls,lw=1.8,label=lab)
    ax.set_xlabel("Zeit  $t$  [s]"); ax.set_ylabel(r"Registerfehler  [$\mu$m]")
    ax.set_xlim(0,8)
    wlegend(ax, fontsize=8)
    ax.set_title(r"Zugstörung auf Feld 1: das Folgefeld bekommt zwei Treffer",
                 fontsize=9.5, loc="left")
    fig.tight_layout(); fig.savefig("fig_dist_decoupler.pdf"); plt.close(fig)
    for mode in ("none","washout","distff"):
        _,_,e2=run(mode)
        print(f"  fig_dist_decoupler {mode}: peak={np.max(np.abs(e2))*1e6:.0f}um")
