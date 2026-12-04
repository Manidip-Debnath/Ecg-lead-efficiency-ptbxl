import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Wedge
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42})
GOLD="#887149"; INK="#222222"; BLUE="#2F5D8C"; RED="#B03A2E"; GREY="#777777"

# ---------- Fig A: how the leads "look" at the heart ----------
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.35),gridspec_kw={"width_ratios":[1,1]})
# frontal plane (hexaxial)
a.set_aspect("equal"); a.axis("off"); a.set_xlim(-1.55,1.55); a.set_ylim(-1.45,1.45)
a.add_patch(Circle((0,0),1.0,fill=False,ec="#bbbbbb",lw=0.8))
a.add_patch(Ellipse((0.04,-0.04),0.34,0.44,angle=-30,fc="#f3d9d3",ec=RED,lw=1))
a.text(0.04,-0.30,"heart",ha="center",va="center",fontsize=6.3,color=RED)
leads={"I":0,"II":60,"III":120,"aVF":90,"aVL":-30,"aVR":-150}
# angle measured clockwise from +x (clinical convention): y screen = -sin
col={"I":BLUE,"II":BLUE,"III":BLUE,"aVR":GREY,"aVL":GREY,"aVF":GREY}
for n,ang in leads.items():
    r=np.deg2rad(ang); x,y=np.cos(r),-np.sin(r)
    a.add_patch(FancyArrowPatch((-0.0,0.0),(1.08*x,1.08*y),arrowstyle="-|>",mutation_scale=7,lw=1.4,color=col[n]))
    a.plot([0,-1.0*x],[0,-1.0*y],color=col[n],lw=0.5,ls=":")
    a.text(1.27*x,1.27*y,f"{n}\n{ang:+d}°" if ang!=0 else f"{n}\n0°",ha="center",va="center",fontsize=7,color=col[n],fontweight="bold")
a.set_title("(a) Limb leads: frontal-plane view",fontsize=8,color=INK,pad=2)
a.text(0,-1.42,"blue = bipolar (Einthoven), grey = augmented",ha="center",fontsize=6.3,color=GREY)
# transverse plane
b.set_aspect("equal"); b.axis("off"); b.set_xlim(-1.5,1.5); b.set_ylim(-1.35,1.5)
b.add_patch(Ellipse((0,0),2.3,1.65,fc="#fafafa",ec="#999999",lw=1))
b.add_patch(Ellipse((0.12,0.12),0.9,0.7,angle=25,fc="#f3d9d3",ec=RED,lw=1))
b.text(0.12,0.12,"heart",ha="center",va="center",fontsize=6.5,color=RED)
b.text(0,1.36,"front (chest wall)",ha="center",fontsize=6.3,color=GREY)
b.text(0,-0.98,"back",ha="center",fontsize=6.3,color=GREY)
b.text(-1.43,0,"right",ha="center",va="center",fontsize=6.3,color=GREY,rotation=90)
b.text(1.43,0,"left",ha="center",va="center",fontsize=6.3,color=GREY,rotation=90)
pos={"V1":(-0.38,0.80),"V2":(-0.05,0.84),"V3":(0.30,0.80),"V4":(0.65,0.68),"V5":(0.92,0.42),"V6":(1.08,0.05)}
for n,(x,y) in pos.items():
    b.add_patch(FancyArrowPatch((x*1.0,y*1.0),(0.12+0.25*(x-0.12),0.12+0.25*(y-0.12)),arrowstyle="-|>",mutation_scale=6,lw=1.0,color=BLUE))
    b.plot([x],[y],"o",ms=4.5,color=BLUE)
    b.text(x+(0.16 if x>0.5 else 0),y+0.17 if y>0.5 else y+0.12,n,ha="center",va="center",fontsize=7.5,color=BLUE,fontweight="bold")
b.set_title("(b) Chest leads: horizontal-plane view",fontsize=8,color=INK,pad=2)
b.text(0,-1.3,"V1-V2 septum, V3-V4 front wall, V5-V6 left side wall",ha="center",fontsize=6.3,color=GREY)
plt.tight_layout(pad=0.4); plt.savefig("fig_leadgeom.pdf",bbox_inches="tight"); plt.close()

# ---------- Fig B: heat map of per-class AUROC ----------
cls=["NORM","MI","STTC","CD","HYP"]; sets=["12","6","3","2","1"]
M=np.array([[0.950,0.929,0.942,0.929,0.906],[0.928,0.884,0.922,0.887,0.833],[0.940,0.923,0.935,0.922,0.882],
            [0.924,0.894,0.914,0.895,0.883],[0.911,0.858,0.861,0.856,0.805]])
fig,ax=plt.subplots(figsize=(3.45,2.2))
im=ax.imshow(M,cmap="YlOrBr_r",vmin=0.78,vmax=0.96,aspect="auto")
ax.set_xticks(range(5)); ax.set_xticklabels(sets); ax.set_yticks(range(5)); ax.set_yticklabels(cls)
ax.set_xlabel("number of leads"); 
for i in range(5):
    for j in range(5):
        ax.text(j,i,f"{M[i,j]:.3f}",ha="center",va="center",fontsize=7,color="black" if M[i,j]>0.86 else "white")
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
plt.tight_layout(pad=0.3); plt.savefig("fig_heat.pdf",bbox_inches="tight"); plt.close()

# ---------- Fig C: single-lead per-class AUROC (three seeds) ----------
leads=["II","V5","I","V1"]
D={"II":[0.905,0.830,0.884,0.881,0.809],"V5":[0.907,0.795,0.921,0.837,0.855],"I":[0.892,0.787,0.878,0.821,0.815],"V1":[0.846,0.799,0.783,0.868,0.819]}
fig,ax=plt.subplots(figsize=(3.45,2.3)); w=0.2; x=np.arange(5)
colors=[BLUE,"#C9A24B",GREY,RED]
for k,(n,c) in enumerate(zip(leads,colors)):
    ax.bar(x+(k-1.5)*w,D[n],w,label=f"lead {n}",color=c)
ax.set_xticks(x); ax.set_xticklabels(cls); ax.set_ylim(0.70,0.95); ax.set_ylabel("test AUROC")
ax.legend(ncol=4,fontsize=6,frameon=False,loc="upper center",bbox_to_anchor=(0.5,1.16),handlelength=1)
ax.grid(axis="y",alpha=0.25); 
for s in ("top","right"): ax.spines[s].set_visible(False)
plt.tight_layout(pad=0.3); plt.savefig("fig_single.pdf",bbox_inches="tight"); plt.close()
print("ok")
