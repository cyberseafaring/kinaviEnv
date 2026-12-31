// Three-DOF MMG reference hull. Yasukawa & Yoshimura (2015), Eqs. 3-24,
// Tables 1 and 3. Positions at midship, local starboard positive, SI units.
// KVLCC2 is a reference shape, not a system identification of an AIS vessel.
#include <cmath>
#include <algorithm>
using std::max;
using std::min;
constexpr double rad=3.141592653589793/180;
inline double clip(double x,double bound){return std::clamp(x,-bound,bound);}
struct Ship {
    double x,y,h,u,v,r,delta,n; // n is revolutions relative to straight trim
};
struct Hull {
    double ref,L,B,d,drag,wake,rate,gain,damping;
    double mass() const {return 1.62*B/L;}
};
inline Ship step(Ship q,const Hull& a,double seconds,double course,double power,bool manual) {
    const double L=a.L,m=a.mass(),xg=.035;
    const double mx=m+.022,my=m+.223,J=m*(.0625+xg*xg)+.011;
    double demand=manual?course:clip(a.gain*(course-q.h)-a.damping*L/a.ref*q.r,35*rad);
    q.delta+=clip(demand-q.delta,a.rate*rad*seconds);
    q.n+=std::clamp(seconds/10.,0.,1.)*(power-q.n);
    const double U=max(.1,std::hypot(q.u,q.v)),b=-std::atan2(q.v,q.u);
    double v=q.v/U,r=q.r*L/U, vv=v*v,rr=r*r;
    double X=-a.drag-.040*vv+.002*v*r+.011*rr+.771*vv*vv;
    double Y=-.315*v+.083*r-1.607*vv*v+.379*vv*r-.391*v*rr+.008*rr*r;
    double N=-.137*v-.049*r-.030*vv*v-.294*vv*r+.055*v*rr-.013*rr*r;
    // Solve the open-water propeller quadratic for equilibrium nD at the reference speed.
    double D=.474038461538*a.d, scale=2*.78*D*D/(L*a.d);
    double w0=1-a.wake;
    double trim=(.2753*w0+std::sqrt(.2753*.2753*w0*w0+4*.2931*(.1385*w0*w0+a.drag/scale)))/(2*.2931);
    double bp=b+.5*r, advance=w0*(1+(1-std::exp(-2*std::abs(bp)))*(bp>0?.6:.1));
    double nd=trim*q.n*a.ref, jp=advance*q.u/nd;
    double kt=.2931-.2753*jp-.1385*jp*jp;
    X+=scale*nd*nd*kt/(U*U);
    double br=b+.71*r, vr=(br<0?.395:.640)*br;
    double slip=.5*(std::sqrt(max(0.,1+8*kt/(3.141592653589793*max(1e-6,jp*jp))))-1);
    double ur=1.09*advance*q.u/U*std::sqrt(.62405*(1+slip)*(1+slip)+.37595);
    double sd=std::sin(q.delta),cd=std::cos(q.delta);
    double fn=(112.5/(320*20.8))*2.747*std::hypot(ur,vr)*(sd*ur-cd*vr);
    X-=.613*fn*sd;
    Y-=1.312*fn*cd;
    N+=(.5+.312*.464)*fn*cd;
    double A=X*U*U+my*q.v*q.r*L+xg*m*q.r*q.r*L*L;
    double C=Y*U*U-mx*q.u*q.r*L, E=N*U*U-xg*m*q.u*q.r*L;
    double det=my*J-xg*xg*m*m;
    double du=seconds*A/(L*mx),dv=seconds*(J*C-xg*m*E)/(det*L);
    double dr=seconds*(my*E-xg*m*C)/(det*L*L);
    double dh=seconds*(q.r+.5*dr),sn=std::sin(q.h+.5*dh),cs=std::cos(q.h+.5*dh);
    q.x+=seconds*((q.u+.5*du)*cs-(q.v+.5*dv)*sn);
    q.y+=seconds*((q.u+.5*du)*sn+(q.v+.5*dv)*cs);
    q.u+=du;q.v+=dv;q.h+=dh;q.r+=dr;
    return q;
}
extern "C" void mmg_step(int n,Ship* q,const Hull* a,double dt,const double* cmd,int manual){
    for(int i=0;i<n;i++) q[i]=step(q[i],a[i],dt,cmd[2*i],cmd[2*i+1],manual);
}
