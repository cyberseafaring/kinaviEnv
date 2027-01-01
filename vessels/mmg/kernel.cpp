#include "mmg_replay.cpp"
#include <vector>
#include <limits>

struct V {
    double x,y;
    V operator+(V a)const{return {x+a.x,y+a.y};}
    V operator-(V a)const{return {x-a.x,y-a.y};}
    V operator*(double s)const{return {x*s,y*s};}
    double dot(V b)const{return x*b.x+y*b.y;}
    double sq()const{return dot(*this);}
    V normal()const{return {-y,x};}
    V unit()const{double d=std::sqrt(sq());return d<1e-7?V{1,0}:(*this)*(1/d);}
};
struct Row{float x,y,px,py,u,v,age,ok,L,B;};
struct Shift{V off,vel;};
struct Contact{V p,v,e;double L,B;int id;};
struct Out{double d,center,bank,adrift,trigger,propagated,change,turn,na,active,shift,rotd;};
inline V heading(double h){return {std::cos(h),std::sin(h)};}
inline V position(Ship q){return {q.x,q.y};}
inline V velocity(Ship q){V e=heading(q.h);return e*q.u+e.normal()*q.v;}
inline double angle(int a){return (a%3-1)*25*rad;}
inline double power(int a){return a<3?1.:.6;}
inline double grid(const unsigned char* g,V p){
    int i=std::lround(p.x*.1)+20,j=std::lround(p.y*.1)+80;
    return (i<0||i>180||j<0||j>160)?0:g[j*181+i];
}
inline double shore(const unsigned char* g, V p,V e,double l,double b){
    V t=e*((l-b)*.5);
    return min({grid(g,p-t),grid(g,p-t*.5),grid(g,p),grid(g,p+t*.5),grid(g,p+t)})-b*.5;
}
// Capsule distance: segment intersection or the smallest of four point-segment distances.
inline double point(V p,V dir,double l){return (p-dir*clip(p.dot(dir),l)).sq();}
inline double gap(V p,V ea,double la,double ba,V eb,double lb,double bb){
    double a=(la-ba)/2,b=(lb-bb)/2,rad=(ba+bb)/2;
    if(p.sq()>(a+b+rad+340)*(a+b+rad+340))return std::sqrt(p.sq())-a-b-rad;
    double det=ea.normal().dot(eb);
    if(std::abs(det)>1e-10 && std::abs(p.dot(eb.normal()))<=a*std::abs(det)
          &&std::abs(p.dot(ea.normal()))<=b*std::abs(det))return -rad;
    return std::sqrt(min({point(p+eb*b,ea,a),point(p-eb*b,ea,a),point(p+ea*a,eb,b),point(p-ea*a,eb,b)}))-rad;
}
inline Contact ego(Ship q,Hull h){return {position(q),velocity(q),heading(q.h),h.L,h.B,-1};}
inline double cpa(V p,V v,double &t){
    t=std::clamp(-p.dot(v)/(v.sq()+1e-8),0.,80.);return (p+v*t).sq();
}
inline void visible(std::vector<Contact>& obs,const Row* r,const Shift* off,int m){
    obs.clear();
    for(int i=0;i<m;i++) if(r[i].age<=30){
        V v=V{r[i].u,r[i].v}+off[i].vel;
        obs.push_back({V{r[i].px,r[i].py}+off[i].off,v,v.unit(),r[i].L,r[i].B,i});
    }
}
// Local displacement-rate residual for a vessel threatened by another contact.
inline V avoid(const Contact &a,const Contact &b){
    V p=b.p-a.p,v=b.v-a.v;
    if(p.sq()>1200*1200||p.dot(v)>=0||a.v.sq()<1.)return {0,0};
    double t;double d=cpa(p,v,t),radius=150+.25*(a.L+b.L);
    if(d>=radius*radius||t>=80)return {0,0};
    double w=(1-std::sqrt(d)/radius)*(1-t/80);
    V perp=a.e.normal();
    int k=a.L<70?0:a.L<100?1:2;
    const double yaw[]={.087184414,.10138801,.082589984},dv[]={.15221047,.15191819,.12721372};
    double side=perp.dot(p+v*t)>0?-1:1;
    return (perp*(side*yaw[k]*std::sqrt(a.v.sq()))-a.e*dv[k])*w;
}
inline Contact unshift(Contact c,const Shift* off){
    c.p=c.p-off[c.id].off;c.v=c.v-off[c.id].vel;c.e=c.v.unit();return c;
}
inline V limited(V a,double bound){return a.sq()>bound*bound?a*(bound/std::sqrt(a.sq())):a;}
void respond(const std::vector<Contact>& obs,Contact own,Shift* off,int m,int kind,Out& stat){
    if(!kind)return;
    std::vector<V> desire(m,V{0,0});
    for(const auto &a:obs){
        if(a.v.sq()<1)continue;
        V v=avoid(a,own);
        if(v.sq()>1e-10)stat.trigger++;
        if(kind>=2){
            V extra{0,0};Contact base=unshift(a,off);
            for(auto &b:obs)if(a.id!=b.id && (b.p-a.p).sq()<1400*1400){
                extra=extra+avoid(a,b)-avoid(base,unshift(b,off));
            }
            if(extra.sq()>1e-8)stat.propagated++;
            v=v+extra;
        }
        desire[a.id]=limited(v*(kind==3?2.:1.),.9);
    }
    for(int i=0;i<m;i++){
        off[i].vel=off[i].vel*.6+desire[i]*.4;
        off[i].off=limited(off[i].off+off[i].vel*10,100.);
        stat.shift=max(stat.shift,std::sqrt(off[i].off.sq()));
    }
}
#include "interaction.cpp"
extern "C" void execute(int n,int m,int time,const int* ids,const Hull* hull,const Row* tr,const unsigned char* maps,
                         Ship* q,Shift* shifts,const int* act,const int* live,int kind,Out* stats){
    std::vector<Contact> obs;
    for(int i=0;i<n;i++)if(live[i]){
        int j=ids[i];const Hull h=hull[j];auto &s=q[i];int a=act[i];auto &st=stats[i];
        auto *off=shifts+i*m;auto *r=tr+(j*19+time)*m;auto *g=maps+j*161*181;
        visible(obs,r,off,m);st.na+=obs.size();
        std::vector<Shift> old(off,off+m);
        if(kind>=4)fitted_response(obs,ego(s,h),off,m,kind,st,*r);
        else respond(obs,ego(s,h),off,m,kind,st);
        Ship path[11];path[0]=s;V dirs[11];dirs[0]=heading(s.h);
        for(int z=1;z<=10;z++){
            auto last=s;s=step(s,h,1,angle(a),power(a),false);path[z]=s;dirs[z]=heading(s.h);
            st.bank=min(st.bank,shore(g,position(s),dirs[z],h.L,h.B));
            st.turn+=std::abs(s.delta-last.delta);
            st.rotd=max(st.rotd,std::abs(s.r));
        }
        for(int k=0;k<m;k++)if(r[k].ok){
            const Row &x=r[k],&y=r[k+m];st.active++;
            V p=V{x.x,x.y}+old[k].off, dp=(V{y.x,y.y}+off[k].off-p)*.1;
            double dist=(p-position(path[0])).sq();
            if(dist>800*800)continue;
            V e=dp.unit();
            for(int z=0;z<=10;z++){
                V rel=p+dp*z-position(path[z]);
                st.center=min(st.center,std::sqrt(rel.sq()));
                st.d=min(st.d,gap(rel,dirs[z],h.L,h.B,e,x.L,x.B));
            }
        }
        st.adrift=max(st.adrift,std::abs(s.y));
    }
}
// Six predictions, each sampled at 10 s intervals over an 80 s horizon.
// mode 0 = pair state, 1 = fleet lag, 2 = fleet MMG, 3 = hull, 4 = sorted hull,
// 5 = pair MMG, 6 = instantaneous course, 7 = legacy straight CPA state.
extern "C" void observe(int n,int m,int t,const int* ids,const Hull* hull,const Row* tr,const unsigned char* maps,
          const Ship* q,const Shift* shifts,const int* live,int mode,float* result,float* planning){
    std::vector<Contact> obs;
    for(int i=0;i<n;i++)if(live[i]){
        int j=ids[i];Hull h=hull[j];auto s=q[i];auto e=ego(s,h);
        visible(obs,tr+(j*19+t)*m,shifts+i*m,m);
        auto g=maps+j*161*181;float* out=result+i*30;
        out[0]=h.ref/7;out[1]=s.u/h.ref;out[2]=s.h/.45;out[3]=s.y/150;
        out[4]=s.x/(180*h.ref);out[5]=t/18.;out[6]=s.r*h.L/h.ref;out[7]=s.v/h.ref;
        out[8]=s.delta/.61;out[9]=s.n;out[10]=h.L/100;out[11]=h.B/20;
        int H=min(18-t,8);
        double best[12],candidate[2][12],rank[]={1e15,1e15};
        std::fill_n(best,12,1e6);std::fill_n(candidate[0],12,1e6);std::fill_n(candidate[1],12,1e6);
        int idx[]={-1,-1};
        V p[6][8],u[6][8];double end[6],lateral[6],marg[6];
        for(int a=0;a<6;a++){
            Ship z=s;double lagh=s.h,lagv=s.u;V lagp=e.p;
            marg[a]=250;
            for(int k=0;k<H;k++){
                double course=angle(a),rpm=power(a);
                if(mode==9 && k>=3){course=clip(-std::atan2(z.y,40*h.ref),25*rad);rpm=1.;}
                for(int l=0;l<10;l++)z=step(z,h,1,course,rpm,false);
                p[a][k]=position(z);u[a][k]=heading(z.h);
                marg[a]=min(marg[a],shore(g,p[a][k],u[a][k],h.L,h.B));
                if(mode==1||mode==6||mode==10||mode==12){
                    double alpha=(mode==1||mode==12)?.45:1;
                    lagv+=alpha*(power(a)*h.ref-lagv);lagh+=alpha*(angle(a)-lagh);
                    lagp=lagp+heading(lagh)*(10*lagv);p[a][k]=lagp;
                }
            }
            end[a]=z.x-s.x;lateral[a]=z.y;
            out[12+a]=std::clamp(marg[a]/150.,0.,1.);
        }
        for(int b=0;b<(int)obs.size();b++){
            auto &c=obs[b];V rel=c.p-e.p;
            double score=1e15,d[12];std::fill_n(d,12,1e6);
            if(rel.sq()<2200*2200) for(int k=0;k<H;k++){
                V tgt=c.p+c.v*(10.*(k+1));
                for(int a=0;a<6;a++){
                    V diff=tgt-p[a][k];int r=a+6*(k/4);
                    double x=mode==3||mode==4||mode==8||mode==9?gap(diff,u[a][k],h.L,h.B,c.e,c.L,c.B):std::sqrt(diff.sq());
                    d[r]=min(d[r],x);score=min(score,x);best[r]=min(best[r],x);
                }
            }
            if(mode==7){double tau;score=cpa(rel,c.v-e.v,tau);}
            if(score<rank[1]){
                int k=score<rank[0]?0:1;
                if(k==0){rank[1]=rank[0];idx[1]=idx[0];std::copy_n(candidate[0],12,candidate[1]);}
                rank[k]=score;idx[k]=b;std::copy_n(d,12,candidate[k]);
            }
        }
        if(mode==0||mode==7){
            for(int k=0;k<2;k++)if(idx[k]>=0){
                auto &c=obs[idx[k]];V p=c.p-e.p,v=c.v-e.v; double tt;
                double dc=std::sqrt(cpa(p,v,tt));float* f=out+18+6*k;
                f[0]=p.x/800;f[1]=p.y/800;f[2]=v.x/8;f[3]=v.y/8;f[4]=tt/80;f[5]=dc/400;
            }
        }else{
            if(mode==5)for(int k=0;k<12;k++)best[k]=min(candidate[0][k],candidate[1][k]);
            if(mode==4){std::sort(best,best+6);std::sort(best+6,best+12);}
            for(int k=0;k<12;k++)out[18+k]=std::clamp(1-best[k]/300.,0.,1.);
        }
        if(planning)for(int a=0;a<6;a++){
            if(mode>=8){
                float *z=planning+(i*6+a)*10;
                z[0]=end[a]/(h.ref*H*10);z[1]=lateral[a];z[2]=marg[a];
                z[3]=best[a];z[4]=best[a+6];continue;
            }
            // Sensitivity to three possible target course changes for scenario MPC.
            float* z=planning+(i*6+a)*10;
            z[0]=end[a]/(h.ref*H*10);z[1]=lateral[a];z[2]=marg[a];z[3]=best[a];z[4]=best[a+6];
            double worst=0,vo=1e6;
            for(auto &c:obs){
                V pp=c.p-e.p;double tc;
                vo=min(vo,std::sqrt(cpa(pp,c.v-heading(angle(a))*(power(a)*h.ref),tc))-.5*(h.L+c.L));
                if(pp.sq()>1700*1700)continue;
                for(double turn:{-10.,0.,10.}){
                    V vv=c.v*std::cos(turn*rad)+c.v.normal()*std::sin(turn*rad);
                    for(int k=0;k<H;k++){
                        double dd=gap(c.p+vv*(10.*(k+1))-p[a][k],u[a][k],h.L,h.B,vv.unit(),c.L,c.B);
                        double risk=std::pow(max(0.,1-dd/180),2)/(1+.12*k);
                        worst=max(worst,risk);
                    }
                }
            }
            z[5]=worst;z[6]=vo;
        }
    }
}

#include "preview.cpp"
#include "recovery.cpp"

// Instantaneous gap to visible contacts only. No historical scoring endpoints.
// A 340 m cap keeps the result inside the exact capsule-distance range.
extern "C" void visible_clearance(int n,int m,int t,const int* ids,const Hull* hull,
    const Row* tr,const unsigned char*,const Ship* q,const Shift* shifts,
    const int* live,double* out){
    std::vector<Contact> contacts;
    for(int i=0;i<n;i++) if(live[i]){
        const int j=ids[i];
        visible(contacts,tr+(j*19+t)*m,shifts+i*m,m);
        const Contact own=ego(q[i],hull[j]);
        double best=340.;
        for(const auto &c:contacts)
            best=min(best,gap(c.p-own.p,own.e,own.L,own.B,c.e,c.L,c.B));
        out[i]=best;
    }
}

// Independent AIS observations, expressed in the local frame at the decision time.
// No scoring positions, hidden replay IDs or future rows are required.
struct Report {float x,y,u,v,age,L,B,hx,hy;};
extern "C" void report_envelope(int n,int m,int t,const int* ids,const Hull* hull,
    const Ship* q,const Report* reports,const int* live,float* out){
    std::vector<Report> relevant;
    for(int i=0;i<n;i++) if(live[i]){
        const auto &s=q[i]; const Hull h=hull[ids[i]];
        const int end=10*(18-t);
        relevant.clear();
        for(int j=0;j<m;j++){
            const auto &c=reports[i*m+j];
            if(c.L<=0 || c.age>90) continue;
            if(c.age<=30 && c.u*c.u+c.v*c.v>=.25) continue;
            V p=V{c.x,c.y}-position(s), v=V{c.u,c.v}-velocity(s);
            double eta=std::clamp(-p.dot(v)/(v.sq()+1.e-8),0.,double(end));
            if((p+v*eta).sq()<=800*800) relevant.push_back(c);
        }
        for(int a=0;a<6;a++){
            Ship ship=s;
            auto block=out+(6*i+a)*3*6;
            for(int k=0;k<=end;k+=5){
                if(k) for(int l=0;l<5;l++)
                    ship=step(ship,h,1,k<=10?angle(a):0.,k<=10?power(a):1.,false);
                for(auto c:relevant){
                    V v{c.u,c.v},p=V{c.x,c.y}+v*k-position(ship);
                    if(p.sq()>700*700) continue;
                    const bool slow=v.sq()<.25;
                    V e{c.hx,c.hy}; const bool known=e.sq()>.5;
                    const V dir=known && slow?e.unit():v.unit();
                    const V own=heading(ship.h);
                    double central=gap(p,own,h.L,h.B,dir,c.L,c.B);
                    double lower=slow?gap(p,own,h.L,h.B,dir,c.L,c.L):central;
                    double upper=slow?gap(p,own,h.L,h.B,dir,c.B,c.B):central;
                    // 0 stale moving, 1 fresh slow, 2 stale slow.
                    if(!slow && c.age<=30) continue;
                    auto b=block+6*(slow?(c.age>30?2:1):0);
                    b[0]=min(double(b[0]),central);
                    if(lower<b[1]){
                        b[1]=lower;b[3]=k;b[4]=c.age;b[5]=known;
                    }
                    b[2]=min(double(b[2]),upper);
                }
            }
        }
    }
}
