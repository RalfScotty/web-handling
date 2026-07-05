#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fairer Benchmark: {PI, PID, PI+Smith, Kalman-DOB} x {ohne, mit Washout-Entkopplung}
Strecke (je Feld, sim_loop-Konvention): edot = d - u(t-Tt)
Kopplung auf Feld 2 (Zwei-Treffer):     d2(t) = [W{d1} + W{u1}](t-Tt)
Messung: Marke je Rapport (ZOH), Rauschen sigma=5um, fester Seed."""
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

PRIM="#1F4E79"; ACC="#C0392B"; GRY="#595959"; SOFT="#EAF0F6"; SAGE="#4E7E5A"; GOLD="#B8860B"
mpl.rcParams.update({
    "font.family":"serif","font.serif":["DejaVu Serif"],
    "mathtext.fontset":"dejavuserif","font.size":10,
    "axes.edgecolor":GRY,"axes.labelcolor":"#222222","axes.titlecolor":PRIM,
    "xtick.color":GRY,"ytick.color":GRY,"axes.linewidth":0.8,
    "lines.linewidth":1.7,"legend.frameon":False,"figure.dpi":130,
})
def styleax(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True,color="#d9d9d9",lw=0.6,alpha=0.9); ax.set_axisbelow(True)

def wlegend(ax, handles=None, labels=None, fontsize=8, loc="upper right"):
    if handles is not None:
        leg=ax.legend(handles,labels,loc=loc,ncol=1,frameon=True,framealpha=1.0,
                      fancybox=False,facecolor="white",edgecolor="#bdbdbd",
                      fontsize=fontsize,borderpad=0.5,labelspacing=0.5,handlelength=1.6)
    else:
        leg=ax.legend(loc=loc,ncol=1,frameon=True,framealpha=1.0,fancybox=False,
                      facecolor="white",edgecolor="#bdbdbd",fontsize=fontsize,
                      borderpad=0.5,labelspacing=0.5,handlelength=1.6)
    leg.get_frame().set_linewidth(0.7); leg.set_zorder(20)
    return leg

# ---------------- Parameter (konsistent zu den Hauptdokumenten) ----------------
Tt   = 0.25            # Totzeit [s]
TR   = 0.392           # Rapportzeit [s] (frev=2.55 Hz)
dt   = 1e-3
T    = 8.0
N    = int(T/dt)
L    = int(round(Tt/dt))
tax  = np.arange(N)*dt
tol  = 50e-6
d1step = 0.8e-3        # Zugstoerung Feld 1 [m/s] ab t=0.5 s
sig_m  = 5e-6          # Markenrauschen [m]
# Regler-Parameter (Dokument-Auslegungen)
Kp_pi, Ti_pi = 1.96, 2.49          # PI: omega_c=2, phiR=50deg
Kp_sm, Ti_sm = 6.2, 0.85           # Smith-Gains (DOB, schneller Task)
Kp_sm2, Ti_sm2 = 3.6, 1.20         # Smith rapportgetaktet (ZOH-Phase!)
Td_pid, Nf   = 0.08, 4.0           # PID: Td=0.32*Tt, Filter N=4
# Kalman-DOB (stationaere Gains je Marke)
K1, K2 = 0.85, 0.6                 # ehat-, dhat-Korrektur (K2 in 1/s)

# Marken-Zeitpunkte + gemeinsames Rauschen (fester Seed, identisch fuer ALLE Varianten)
mark_idx = np.arange(int(0.05/dt), N, int(round(TR/dt)))
rng = np.random.default_rng(42)
mark_noise = sig_m*rng.standard_normal(len(mark_idx))
# langsame Zugdrift (Random Walk), fuer ALLE Varianten identisch
rng2 = np.random.default_rng(7)
drift = np.cumsum(rng2.standard_normal(N))*np.sqrt(dt)*2e-5   # ~0.1 mm/s Skala
drift -= drift[0]

def simulate(ctrl, decouple):
    """PI/PID/Smith: rapportgetaktet (u haelt zwischen Marken).
       DOB: schneller Task (dt) + Markenkorrektur. 'off': u=0."""
    d1 = np.where(tax>=0.5, d1step, 0.0) + drift
    e1=np.zeros(N); u1=np.zeros(N)
    e2=np.zeros(N); u2=np.zeros(N)
    z1=z2=0.0; z1p=z2p=0.0; mi=0
    u1fb=np.zeros(N); u2fb=np.zeros(N)   # nur Feedback-Anteil (fuer Smith-Pending)
    I1=I2=0.0
    eh1=eh2=0.0; dh1=dh2=0.0
    p_t=p_d=p_c=0.0
    wbuf=np.zeros(N)
    c1=c2=0.0                      # gehaltene Reglerausgaenge (Rapporttakt)
    for k in range(N):
        # ---- Strecke (mit altem u) ----
        u1d = u1[k-L] if k-L>=0 else 0.0
        u2d = u2[k-L] if k-L>=0 else 0.0
        e1[k]=(e1[k-1] if k>0 else 0.0)+(d1[k]-u1d)*dt
        p_d += (d1[k]-p_d)*dt/Tt
        u1prev = u1[k-1] if k>0 else 0.0
        p_t += (u1prev-p_t)*dt/Tt
        wbuf[k]=(d1[k]-p_d)+(u1prev-p_t)          # W{d1}+W{u1}
        d2 = wbuf[k-L] if k-L>=0 else 0.0
        e2[k]=(e2[k-1] if k>0 else 0.0)+(d2-u2d)*dt
        # ---- DOB: Praediktion im schnellen Task ----
        eh1 += (dh1 - u1d)*dt
        eh2 += (dh2 - u2d)*dt
        new_mark = (mi<len(mark_idx) and k==mark_idx[mi])
        if new_mark:
            z1p,z2p = z1,z2
            z1 = e1[k]+mark_noise[mi]
            z2 = e2[k]+mark_noise[-1-mi]
            nu1=z1-eh1; nu2=z2-eh2
            eh1+=K1*nu1; dh1+=K2*nu1
            eh2+=K1*nu2; dh2+=K2*nu2
            mi+=1
        # ---- Regler ----
        if ctrl=='dob':
            # schneller Task: PI+Smith auf ehat, plus Stoeraufschaltung dhat
            I1 += eh1*dt; I2 += eh2*dt
            pend1=np.sum(u1fb[max(0,k-L):k])*dt
            pend2=np.sum(u2fb[max(0,k-L):k])*dt
            c1 = Kp_sm*(eh1-pend1) + (Kp_sm/Ti_sm)*I1 + dh1
            c2 = Kp_sm*(eh2-pend2) + (Kp_sm/Ti_sm)*I2 + dh2
        elif new_mark and ctrl!='off':
            # Rapporttakt: neuer Stellwert nur an der Marke
            if ctrl=='pi':
                I1 += z1*TR; I2 += z2*TR
                c1 = Kp_pi*z1 + (Kp_pi/Ti_pi)*I1
                c2 = Kp_pi*z2 + (Kp_pi/Ti_pi)*I2
            elif ctrl=='pid':
                I1 += z1*TR; I2 += z2*TR
                dz1=(z1-z1p)/TR; dz2=(z2-z2p)/TR   # D ueber Markendifferenz
                c1 = Kp_pi*z1 + (Kp_pi/Ti_pi)*I1 + Kp_pi*Td_pid*dz1
                c2 = Kp_pi*z2 + (Kp_pi/Ti_pi)*I2 + Kp_pi*Td_pid*dz2
            elif ctrl=='smith':
                I1 += z1*TR; I2 += z2*TR
                pend1=np.sum(u1fb[max(0,k-L):k])*dt
                pend2=np.sum(u2fb[max(0,k-L):k])*dt
                c1 = Kp_sm2*(z1-pend1) + (Kp_sm2/Ti_sm2)*I1
                c2 = Kp_sm2*(z2-pend2) + (Kp_sm2/Ti_sm2)*I2
        # ---- Entkoppler ----
        if decouple and ctrl!='off':
            p_c += (u1prev-p_c)*dt/Tt
            comp = u1prev-p_c
        else:
            comp=0.0
        u1fb[k]=c1; u2fb[k]=c2
        u1[k]=c1
        u2[k]=c2+comp
    return e1,e2,u1

# ---------------- Kennzahlen ----------------
def metrics(e):
    seg=e[int(0.5/dt):]
    mx=np.max(np.abs(seg))*1e6
    rms=np.sqrt(np.mean(seg**2))*1e6
    rms_late=np.sqrt(np.mean(e[int(4.0/dt):]**2))*1e6
    # Beruhigungszeit: letztes Verlassen des Toleranzbands nach Stoerung
    out=np.where(np.abs(seg)>tol)[0]
    ts=(out[-1]*dt) if len(out)>0 else 0.0
    return mx,rms,ts,rms_late

CTRLS=[('pi','PI',ACC,'-'),('pid','PID',GOLD,'--'),('smith','PI+Smith',PRIM,'-'),('dob','Kalman-DOB',SAGE,'-')]

if __name__=="__main__":
    results={}
    for c,_,_,_ in CTRLS:
        for dec in (False,True):
            e1,e2,u1=simulate(c,dec)
            results[(c,dec)]=(e1,e2,u1)
    e1_off,e2_off,_=simulate("off",False)
    print(f"aus: e1(8s)={e1_off[-1]*1e3:.1f} mm, max|e2|={np.max(np.abs(e2_off[int(0.5/dt):]))*1e6:.0f} um")

    # -------- Fig 1: e1 (Reglervergleich; Entkopplung irrelevant fuer e1) --------
    fig,ax=plt.subplots(figsize=(7.0,3.4)); styleax(ax)
    ax.axhspan(-tol*1e6,tol*1e6,color=SOFT,zorder=0)
    ax.axhline(0,color=GRY,lw=0.7)
    ax.plot(tax,np.clip(e1_off*1e6,-50,460),color="#bbbbbb",lw=1.4,ls=":",
            label="Regler aus (läuft weg)")
    for c,lab,col,ls in CTRLS:
        e1,_,_=results[(c,False)]
        ax.plot(tax,e1*1e6,color=col,ls=ls,label=lab)
    ax.set_xlabel("Zeit  $t$  [s]"); ax.set_ylabel(r"Feld 1:  $e_1$  [$\mu$m]")
    ax.set_xlim(0,T); ax.set_ylim(-120,460)
    ax.annotate("Zugstörung 0,8 mm/s", xy=(0.5,0), xytext=(0.7,-95), color=ACC,
                fontsize=8, arrowprops=dict(arrowstyle="->",color=ACC,lw=0.9))
    wlegend(ax,fontsize=8)
    ax.set_title("Störantwort Feld 1: was der Regler selbst leistet",fontsize=9.5,loc="left")
    fig.tight_layout(); fig.savefig("fig_cmp_e1.pdf"); plt.close(fig)

    # -------- Fig 2: e2 (2 Panels: ohne / mit Entkopplung) --------
    fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,3.2),sharey=True)
    for ax,dec,ttl in [(a1,False,"ohne Entkopplung"),(a2,True,"mit Washout-Entkopplung $W(s)$")]:
        styleax(ax)
        ax.axhspan(-tol*1e6,tol*1e6,color=SOFT,zorder=0)
        ax.axhline(0,color=GRY,lw=0.7)
        for c,lab,col,ls in CTRLS:
            _,e2,_=results[(c,dec)]
            ax.plot(tax,e2*1e6,color=col,ls=ls,label=lab)
        ax.set_xlabel("Zeit  $t$  [s]"); ax.set_xlim(0,T)
        ax.set_title(ttl,fontsize=9.5,loc="left")
    a1.set_ylabel(r"Folgefeld:  $e_2$  [$\mu$m]")
    wlegend(a2,fontsize=8)
    fig.tight_layout(); fig.savefig("fig_cmp_e2.pdf"); plt.close(fig)

    # -------- Fig 3: Balken max|e2| aller 8 Varianten --------
    labs=[]; vals=[]; cols=[]
    for c,lab,col,_ in CTRLS:
        for dec in (False,True):
            _,e2,_=results[(c,dec)]
            labs.append(lab+("\n+ $W$" if dec else "\nohne"))
            vals.append(np.max(np.abs(e2[int(0.5/dt):]))*1e6)
            cols.append(col if dec else col+"66")
    fig,ax=plt.subplots(figsize=(7.0,3.0)); styleax(ax)
    x=np.arange(len(vals))
    b=ax.bar(x,vals,color=cols,edgecolor=GRY,lw=0.5)
    ax.axhline(tol*1e6,color=ACC,lw=1.0,ls="--")
    ax.text(len(vals)-0.4,tol*1e6+4,"Toleranz",color=ACC,fontsize=8,ha="right")
    for xi,v in zip(x,vals):
        ax.text(xi,v+3,f"{v:.0f}",ha="center",fontsize=7.5,color="#222222")
    ax.set_xticks(x); ax.set_xticklabels(labs,fontsize=7.5)
    ax.set_ylabel(r"$\max|e_2|$  [$\mu$m]")
    ax.set_title("Alle acht Varianten: Störung ins Folgefeld",fontsize=9.5,loc="left")
    fig.tight_layout(); fig.savefig("fig_cmp_bars.pdf"); plt.close(fig)

    # -------- Kennzahlen-Tabelle (fuer LaTeX) --------
    print("Variante              max|e1|  RMSe1  RMSspaet t_s1  max|e2|(ohne) max|e2|(mit W)")
    for c,lab,_,_ in CTRLS:
        e1,_,_=results[(c,False)]
        m1,r1,t1,rl1=metrics(e1)
        _,e2a,_=results[(c,False)]; _,e2b,_=results[(c,True)]
        m2a=np.max(np.abs(e2a[int(0.5/dt):]))*1e6
        m2b=np.max(np.abs(e2b[int(0.5/dt):]))*1e6
        print(f"{lab:20s}  {m1:6.0f}  {r1:6.1f}  {rl1:6.1f}  {t1:4.2f}   {m2a:8.0f}      {m2b:8.0f}")

# ================================================================
# ERWEITERUNG: Szenarien B/C/D, Rauschen, Robustheit, Stellaktivitaet
# ================================================================
_rngu = np.random.default_rng(42)
mark_unit = _rngu.standard_normal(len(mark_idx))          # Einheitsrauschen (fix)
mark_unit2 = _rngu.standard_normal(len(mark_idx))

def run_general(ctrl, decouple, d1_arr, sigma, Lm=None, full=False):
    """Const-v-Engine, parametrisiert: Stoerung d1_arr, Markenrauschen sigma,
       Regler-MODELL-Totzeit Lm (Samples; Strecke nutzt immer L)."""
    if Lm is None: Lm=L
    e1=np.zeros(N); u1=np.zeros(N); e2=np.zeros(N); u2=np.zeros(N)
    z1=z2=0.0; z1p=z2p=0.0; mi=0
    u1fb=np.zeros(N); u2fb=np.zeros(N)
    I1=I2=0.0; eh1=eh2=0.0; dh1=dh2=0.0
    p_t=p_d=p_c=0.0; wbuf=np.zeros(N); c1=c2=0.0; comp_arr=np.zeros(N)
    for k in range(N):
        u1d=u1[k-L] if k-L>=0 else 0.0
        u2d=u2[k-L] if k-L>=0 else 0.0
        e1[k]=(e1[k-1] if k>0 else 0.0)+(d1_arr[k]-u1d)*dt
        p_d += (d1_arr[k]-p_d)*dt/Tt
        u1prev=u1[k-1] if k>0 else 0.0
        p_t += (u1prev-p_t)*dt/Tt
        wbuf[k]=(d1_arr[k]-p_d)+(u1prev-p_t)
        d2=wbuf[k-L] if k-L>=0 else 0.0
        e2[k]=(e2[k-1] if k>0 else 0.0)+(d2-u2d)*dt
        # DOB-Praediktion mit MODELL-Totzeit Lm
        u1dm=u1[k-Lm] if k-Lm>=0 else 0.0
        u2dm=u2[k-Lm] if k-Lm>=0 else 0.0
        eh1 += (dh1-u1dm)*dt; eh2 += (dh2-u2dm)*dt
        new_mark=(mi<len(mark_idx) and k==mark_idx[mi])
        if new_mark:
            z1p,z2p=z1,z2
            z1=e1[k]+sigma*mark_unit[mi]
            z2=e2[k]+sigma*mark_unit2[mi]
            nu1=z1-eh1; nu2=z2-eh2
            eh1+=K1*nu1; dh1+=K2*nu1
            eh2+=K1*nu2; dh2+=K2*nu2
            mi+=1
        if ctrl=='dob':
            I1+=eh1*dt; I2+=eh2*dt
            pend1=np.sum(u1fb[max(0,k-Lm):k])*dt
            pend2=np.sum(u2fb[max(0,k-Lm):k])*dt
            c1=Kp_sm*(eh1-pend1)+(Kp_sm/Ti_sm)*I1+dh1
            c2=Kp_sm*(eh2-pend2)+(Kp_sm/Ti_sm)*I2+dh2
        elif new_mark and ctrl!='off':
            if ctrl=='pi':
                I1+=z1*TR; I2+=z2*TR
                c1=Kp_pi*z1+(Kp_pi/Ti_pi)*I1
                c2=Kp_pi*z2+(Kp_pi/Ti_pi)*I2
            elif ctrl=='pid':
                I1+=z1*TR; I2+=z2*TR
                dz1=(z1-z1p)/TR; dz2=(z2-z2p)/TR
                c1=Kp_pi*z1+(Kp_pi/Ti_pi)*I1+Kp_pi*Td_pid*dz1
                c2=Kp_pi*z2+(Kp_pi/Ti_pi)*I2+Kp_pi*Td_pid*dz2
            elif ctrl=='smith':
                I1+=z1*TR; I2+=z2*TR
                pend1=np.sum(u1fb[max(0,k-Lm):k])*dt
                pend2=np.sum(u2fb[max(0,k-Lm):k])*dt
                c1=Kp_sm2*(z1-pend1)+(Kp_sm2/Ti_sm2)*I1
                c2=Kp_sm2*(z2-pend2)+(Kp_sm2/Ti_sm2)*I2
        if decouple and ctrl!='off':
            p_c += (u1prev-p_c)*dt/Tt
            comp=u1prev-p_c
        else:
            comp=0.0
        u1fb[k]=c1; u2fb[k]=c2; comp_arr[k]=comp
        u1[k]=c1; u2[k]=c2+comp
    if full:
        return e1,e2,u1,u2fb.copy(),comp_arr,u2
    return e1,e2,u1

def stellrate(u):
    """mittlere |du|/dt ab 2 s, in (mm/s)/s"""
    du=np.abs(np.diff(u[int(2.0/dt):]))
    return np.mean(du)/dt*1e3

# ---------- Szenario B: zylindersynchron + ILC-Ausblick ----------
A_osc=1.3e-3
d1_sync = A_osc*np.sin(2*np.pi*(1.0/TR)*tax)      # f_rev = 1/TR
def run_ilc_sync(sigma=5e-6, niter=6, gamma_d=0.5):
    Mrev=int(round(TR/dt))
    Ni=20*Mrev                                  # ganzzahlige Umlaeufe: Phasen-Alignment!
    ti=np.arange(Ni)*dt
    dsync=A_osc*np.sin(2*np.pi/TR*ti)
    uff=np.zeros(Mrev)
    e_last=None; u_last=None
    for it in range(niter):
        e1=np.zeros(Ni); u1=np.zeros(Ni); I1=0.0
        for k in range(Ni):
            u1d=u1[k-L] if k-L>=0 else 0.0
            e1[k]=(e1[k-1] if k>0 else 0.0)+(dsync[k]-u1d)*dt
            # schneller Task (kontinuierliche Schaetzung): kein Marken-Aliasing
            I1+=e1[k]*dt
            u1[k]=Kp_pi*e1[k]+(Kp_pi/Ti_pi)*I1+uff[k%Mrev]
        # D-Typ-Update, zyklisch, Vorhalt L, nullphasiges Q
        eseg=e1[-Mrev:]
        de=(np.roll(eseg,-1)-np.roll(eseg,1))/(2*dt)
        uff=uff+gamma_d*np.roll(de,-L)
        w=max(3,Mrev//16); ker=np.ones(w)/w
        cc=lambda x: np.real(np.fft.ifft(np.fft.fft(x)*np.fft.fft(ker,len(x))))
        uff=cc(cc(uff)[::-1])[::-1]
        e_last=e1; u_last=u1
    return e_last,u_last

# ---------- Szenario D: Geschwindigkeitsrampe (Laengen-Engine) ----------
def run_ramp(ctrl, tt_track=True, sigma=0.0, Tsim=10.0, ka=0.9e-3, ff=False):
    Nr=int(Tsim/dt); tr=np.arange(Nr)*dt
    vline=np.where(tr<2.0, 2.0, np.where(tr<5.0, 2.0+(tr-2.0)/3.0*2.0, 4.0))
    a=np.gradient(vline,dt)
    d1=ka*a                                   # rampenproportionale Zugstoerung
    d1=d1+np.where(tr>=7.0, 0.8e-3, 0.0)      # Stoersprung bei hoher Geschwindigkeit
    xi=np.cumsum(vline)*dt
    Lspan=0.5                                  # =v0*Tt0
    LR=2.0*TR                                  # Rapportlaenge 0.784 m
    src=np.searchsorted(xi, xi-Lspan)          # Laengen-Delay-Quelle je k
    e1=np.zeros(Nr); u1=np.zeros(Nr); u1fb=np.zeros(Nr)
    I1=0.0; z1=0.0; z1p=0.0; c1=0.0
    eh1=0.0; dh1=0.0
    L0=int(round(Tt/dt))                       # fester Zeitpuffer (0.25 s)
    next_mark=LR; t_lastmark=0.0
    rng=np.random.default_rng(11); e_marks=[]
    for k in range(Nr):
        u1d=u1[src[k]] if xi[k]>=Lspan else 0.0
        e1[k]=(e1[k-1] if k>0 else 0.0)+(d1[k]-u1d)*dt
        # DOB-Praediktion: Modell-Delay je nach Nachfuehrung
        if tt_track:
            u1dm=u1[src[k]] if xi[k]>=Lspan else 0.0
        else:
            u1dm=u1[k-L0] if k-L0>=0 else 0.0
        eh1 += (dh1-u1dm)*dt
        if xi[k]>=next_mark:
            TRk=max(tr[k]-t_lastmark,1e-3); t_lastmark=tr[k]; next_mark+=LR
            z1p=z1; z1=e1[k]+sigma*rng.standard_normal()
            nu=z1-eh1; eh1+=K1*nu; dh1+=K2*nu
            if ctrl=='pi':
                I1+=z1*TRk; c1=Kp_pi*z1+(Kp_pi/Ti_pi)*I1
            elif ctrl=='pid':
                I1+=z1*TRk; c1=Kp_pi*z1+(Kp_pi/Ti_pi)*I1+Kp_pi*Td_pid*(z1-z1p)/TRk
            elif ctrl=='smith':
                I1+=z1*TRk
                if tt_track:
                    pend=np.sum(u1fb[src[k]:k])*dt
                else:
                    pend=np.sum(u1fb[max(0,k-L0):k])*dt
                c1=Kp_sm2*(z1-pend)+(Kp_sm2/Ti_sm2)*I1
        if ctrl=='dob':
            I1+=eh1*dt
            if tt_track:
                pend=np.sum(u1fb[src[k]:k])*dt
            else:
                pend=np.sum(u1fb[max(0,k-L0):k])*dt
            c1=Kp_sm*(eh1-pend)+(Kp_sm/Ti_sm)*I1+dh1
        u1fb[k]=c1; u1[k]=c1+(ka*a[k] if ff else 0.0)
    return tr,vline,d1,e1


# ================= F4: zylindersynchron =================
def fig_cmp_sync():
    Mrev=int(round(TR/dt))
    # (a) rapportgetakteter PI (repraesentativ; PID/Smith/DOB deckungsgleich)
    e_rp,_,u_rp=run_general('pi', True, d1_sync, 5e-6)
    # (b) schneller PI (kontinuierliche Schaetzung, kein Aliasing)
    e_f=np.zeros(N); u_f=np.zeros(N); I=0.0
    for k in range(N):
        ud=u_f[k-L] if k-L>=0 else 0.0
        e_f[k]=(e_f[k-1] if k>0 else 0.0)+(d1_sync[k]-ud)*dt
        I+=e_f[k]*dt; u_f[k]=Kp_pi*e_f[k]+(Kp_pi/Ti_pi)*I
    # (c) offene Kette als Referenz
    e_o=np.cumsum(d1_sync)*dt
    # (d) ILC final
    e_ilc,_=run_ilc_sync(niter=7, gamma_d=0.5)
    ti=np.arange(len(e_ilc))*dt
    win=(tax>=4.0)&(tax<=7.8); wi=(ti>=4.0)&(ti<=7.8)
    amp=lambda x: (np.max(x)-np.min(x))/2*1e6
    a_rp=amp(e_rp[win]); a_f=amp(e_f[win]); a_i=amp(e_ilc[wi]); a_o=amp(e_o[win])
    m_rp=(np.mean(e_rp[(tax>=7.0)&(tax<=7.8)])-np.mean(e_rp[(tax>=4.0)&(tax<=4.8)]))*1e6
    fig,ax=plt.subplots(figsize=(7.0,3.3)); styleax(ax)
    ax.axhspan(-tol*1e6,tol*1e6,color=SOFT,zorder=0)
    ax.axhline(0,color=GRY,lw=0.7)
    ax.plot(tax[win],(e_o[win]-np.mean(e_o[win]))*1e6,color="#bbbbbb",ls=":",lw=1.3,
            label=f"Regler aus ({a_o:.0f} $\\mu$m)")
    ax.plot(tax[win],e_rp[win]*1e6,color=ACC,label=f"PI rapportgetaktet ({a_rp:.0f} $\\mu$m)")
    ax.plot(tax[win],e_f[win]*1e6,color=GRY,ls="--",lw=1.3,label=f"PI schneller Task ({a_f:.0f} $\\mu$m)")
    ax.plot(ti[wi],e_ilc[wi]*1e6,color=SAGE,lw=1.9,label=f"+ ILC, 7 Umläufe ({a_i:.0f} $\\mu$m)")
    ax.set_xlabel("Zeit  $t$  [s]"); ax.set_ylabel(r"$e_1$  [$\mu$m]")
    ax.set_xlim(4.0,7.8); ax.set_ylim(-230,230)
    ax.text(4.35,185,"Aliasing bei $d{=}1$: Marke tastet stets dieselbe Phase ab\n"
            r"$\Rightarrow$ Feedback sieht Gleichwert, nicht die Schwingung",
            color=ACC,fontsize=7.8,va="top")
    wlegend(ax,fontsize=8)
    ax.set_title("Zylindersynchrone Störung: Lernen schlägt Regeln",fontsize=9.5,loc="left")
    fig.tight_layout(); fig.savefig("fig_cmp_sync.pdf"); plt.close(fig)
    print(f"  sync: aus={a_o:.0f} rapport={a_rp:.0f} fast={a_f:.0f} ilc={a_i:.1f} um, drift={m_rp:+.0f} um")
    return a_o,a_rp,a_f,a_i,m_rp

# ================= F5: Drift, Rauschen, Stellaktivitaet =================
def fig_cmp_noise():
    res={}
    for c,_,_,_ in CTRLS:
        for sg in (0.0,5e-6):
            e1,_,u1=run_general(c, True, drift.copy(), sg)
            seg=slice(int(2.0/dt),N)
            res[(c,sg)]=(np.sqrt(np.mean(e1[seg]**2))*1e6, stellrate(u1))
    fig,(a1,a2)=plt.subplots(1,2,figsize=(7.2,3.3))
    labs=[lab for _,lab,_,_ in CTRLS]; x=np.arange(4); wd=0.36
    for ax,idx,ylab,ttl in [(a1,0,r"RMS $e_1$  [$\mu$m]","Regelgüte bei Zugdrift"),
                             (a2,1,r"Stellrate  [(mm/s)/s]","Preis: Stellaktivität")]:
        styleax(ax)
        v0=[res[(c,0.0)][idx] for c,_,_,_ in CTRLS]
        v5=[res[(c,5e-6)][idx] for c,_,_,_ in CTRLS]
        if idx==1: v0=[v*1e3 for v in v0]; v5=[v*1e3 for v in v5]
        ax.bar(x-wd/2,v0,wd,color=PRIM,alpha=0.45,edgecolor=GRY,lw=0.5,label="ohne Rauschen")
        ax.bar(x+wd/2,v5,wd,color=PRIM,edgecolor=GRY,lw=0.5,label=r"$\sigma=5\,\mu$m")
        for xi,(va,vb) in enumerate(zip(v0,v5)):
            ax.text(xi-wd/2,va,f"{va:.0f}",ha="center",va="bottom",fontsize=7)
            ax.text(xi+wd/2,vb,f"{vb:.0f}",ha="center",va="bottom",fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(labs,fontsize=7.5)
        ax.set_ylabel(ylab); ax.set_title(ttl,fontsize=9.5,loc="left")
    wlegend(a1,fontsize=7.5,loc="upper left")
    a1.set_ylim(0,16.5); a2.set_ylim(0,215)
    fig.subplots_adjust(left=0.085,right=0.985,bottom=0.13,top=0.90,wspace=0.27)
    fig.savefig("fig_cmp_noise.pdf"); plt.close(fig)
    for c,_,_,_ in CTRLS:
        print(f"  noise {c:6s}: RMS {res[(c,0.0)][0]:.1f}/{res[(c,5e-6)][0]:.1f} um  Rate {res[(c,0.0)][1]*1e3:.2f}/{res[(c,5e-6)][1]*1e3:.2f}")
    return res

# ================= F6: Geschwindigkeitsrampe =================
def fig_cmp_ramp():
    tr,vl,d1,e_pi   = run_ramp('pi',   tt_track=True)
    _,_,_,e_st      = run_ramp('smith',tt_track=True)
    _,_,_,e_sf      = run_ramp('smith',tt_track=False)
    _,_,_,e_ff      = run_ramp('smith',tt_track=True, ff=True)
    _,_,_,e_dt      = run_ramp('dob',  tt_track=True)
    fig,(a0,ax)=plt.subplots(2,1,figsize=(7.0,4.4),sharex=True,
                             gridspec_kw={'height_ratios':[1,2.6]})
    styleax(a0); styleax(ax)
    a0.plot(tr,vl,color=PRIM); a0.set_ylabel("$v$ [m/s]")
    a0.set_ylim(1.8,4.4)
    a0.annotate("Störsprung 0,8 mm/s",xy=(7.0,4.0),xytext=(7.6,2.4),color=ACC,
                fontsize=8,arrowprops=dict(arrowstyle="->",color=ACC,lw=0.9))
    a0.axvspan(2,5,color=SOFT,alpha=0.8,zorder=0)
    a0.text(3.5,4.15,"Rampe",ha="center",fontsize=8,color=PRIM)
    a0.set_title("Liniengeschwindigkeit 2 $\\to$ 4 m/s: Rampe und Störung bei hoher Geschwindigkeit",
                 fontsize=9.5,loc="left")
    ax.axhspan(-tol*1e6,tol*1e6,color=SOFT,zorder=0)
    ax.axhline(0,color=GRY,lw=0.7)
    ax.plot(tr,e_pi*1e6,color=ACC,label="PI")
    ax.plot(tr,e_st*1e6,color=PRIM,label="Smith, $T_\\mathrm{t}$ nachgeführt (Längen-FIFO)")
    ax.plot(tr,e_sf*1e6,color=GRY,ls="--",lw=1.3,label="Smith, $T_\\mathrm{t}$ fest (Zeitpuffer)")
    ax.plot(tr,e_ff*1e6,color=SAGE,label="Smith + Rampen-FF $k_a\\dot v$")
    ax.set_xlabel("Zeit  $t$  [s]"); ax.set_ylabel(r"$e_1$  [$\mu$m]")
    ax.set_xlim(0,10); ax.set_ylim(-160,420)
    mx=lambda e,t0,t1: np.max(np.abs(e[(tr>=t0)&(tr<=t1)]))*1e6
    ax.annotate(f"Rampenfehler {mx(e_st,2,5.6):.0f} $\\mu$m = Physik",
                xy=(4.1,mx(e_st,2,5.6)*0.92),xytext=(0.4,330),color=PRIM,fontsize=8,
                arrowprops=dict(arrowstyle="->",color=PRIM,lw=0.9))
    ax.annotate(f"mit FF: {mx(e_ff,2,5.6):.0f} $\\mu$m",
                xy=(3.4,mx(e_ff,2,5.6)*0.9),xytext=(0.4,215),color=SAGE,fontsize=8,
                arrowprops=dict(arrowstyle="->",color=SAGE,lw=0.9))
    wlegend(ax,fontsize=7.5)
    fig.tight_layout(); fig.savefig("fig_cmp_ramp.pdf"); plt.close(fig)
    print(f"  ramp: PI ramp={mx(e_pi,2,5.6):.0f} post={mx(e_pi,7,10):.0f} end={e_pi[-1]*1e6:+.0f}")
    print(f"        smith track ramp={mx(e_st,2,5.6):.0f} post={mx(e_st,7,10):.0f} end={e_st[-1]*1e6:+.0f} | fest ramp={mx(e_sf,2,5.6):.0f} post={mx(e_sf,7,10):.0f} end={e_sf[-1]*1e6:+.0f}")
    print(f"        smith+FF ramp={mx(e_ff,2,5.6):.0f} | dob post={mx(e_dt,7,10):.0f} end={e_dt[-1]*1e6:+.0f}")

def fig_robust():
    print("  Robustheit (Szenario A, Modell-Totzeit Lm = 0.8/1.0/1.2 L):")
    out={}
    for c in ('smith','dob'):
        for f in (0.8,1.0,1.2):
            e1,_,u1=run_general(c, True, np.where(tax>=0.5,d1step,0.0)+drift, 5e-6, Lm=int(round(f*L)))
            seg=e1[int(0.5/dt):]
            mxv=np.max(np.abs(seg))*1e6
            outb=np.where(np.abs(seg)>tol)[0]; ts=outb[-1]*dt if len(outb) else 0.0
            rl=np.sqrt(np.mean(e1[int(4.0/dt):]**2))*1e6
            out[(c,f)]=(mxv,ts,rl)
            print(f"    {c:5s} {f:.1f}L: max={mxv:.0f} ts={ts:.2f} RMSspaet={rl:.1f}")
    return out



# ================= F7: Stellgroessen (Reglerausgaenge + Entkoppler) =================
def fig_cmp_u():
    d1A=np.where(tax>=0.5,d1step,0.0)+drift
    _,_,u1,v2_m,comp,u2t = run_general('smith', True,  d1A, 5e-6, full=True)
    _,_,_ ,v2_o,_,_      = run_general('smith', False, d1A, 5e-6, full=True)
    fig,(a1,a2)=plt.subplots(2,1,figsize=(7.0,4.6),sharex=True)
    styleax(a1); styleax(a2)
    # --- Achse 1 ---
    a1.axhline(0,color=GRY,lw=0.7)
    a1.plot(tax,u1*1e3,color=PRIM,label=r"Reglerausgang $u_1$ (Smith)")
    a1.axhline(d1step*1e3,color=ACC,ls="--",lw=1.0)
    a1.text(7.85,d1step*1e3+0.03,r"Störung $d_1$",color=ACC,fontsize=8,ha="right")
    a1.set_ylabel(r"$u_1$  [mm/s]"); a1.set_ylim(-0.15,1.45)
    a1.annotate("Rapport-Treppe (ZOH)",xy=(1.25,u1[int(1.25/dt)]*1e3),
                xytext=(2.6,0.32),color=PRIM,fontsize=8,
                arrowprops=dict(arrowstyle="->",color=PRIM,lw=0.9))
    wlegend(a1,fontsize=8,loc="lower right")
    a1.set_title("Stellgrößen in Szenario A: wer arbeitet wo?",fontsize=9.5,loc="left")
    # --- Achse 2 ---
    a2.axhline(0,color=GRY,lw=0.7)
    a2.plot(tax,comp*1e3,color=SAGE,label=r"Entkoppler-Ausgang $W\{u_1\}$")
    a2.plot(tax,v2_m*1e3,color=PRIM,label=r"Reglerausgang $v_2$ (mit $W$)")
    a2.plot(tax,v2_o*1e3,color=ACC,ls="--",lw=1.3,label=r"Reglerausgang $v_2$ (ohne $W$)")
    a2.plot(tax,u2t*1e3,color=GRY,ls=":",lw=1.0,label=r"gesamt $u_2=v_2+W\{u_1\}$")
    a2.set_xlabel("Zeit  $t$  [s]"); a2.set_ylabel(r"Achse 2  [mm/s]")
    a2.set_xlim(0,T); a2.set_ylim(-0.8,1.55)
    a2.annotate("Gleichanteil stirbt im Washout",
                xy=(3.6,comp[int(3.6/dt)]*1e3),xytext=(4.3,0.62),color=SAGE,fontsize=8,
                arrowprops=dict(arrowstyle="->",color=SAGE,lw=0.9))
    wlegend(a2,fontsize=7.5)
    fig.tight_layout(); fig.savefig("fig_cmp_u.pdf"); plt.close(fig)
    r_m=np.sqrt(np.mean(v2_m[int(0.5/dt):]**2))*1e3
    r_o=np.sqrt(np.mean(v2_o[int(0.5/dt):]**2))*1e3
    print(f"  u-fig: max|comp|={np.max(np.abs(comp))*1e3:.2f}  max|v2 mit|={np.max(np.abs(v2_m))*1e3:.2f}"
          f"  ohne={np.max(np.abs(v2_o))*1e3:.2f} mm/s | RMS v2 mit/ohne={r_m:.3f}/{r_o:.3f} -> Faktor {r_o/r_m:.1f}")
