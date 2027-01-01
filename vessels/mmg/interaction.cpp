// Incremental response around the recorded traffic. Slot zero is excluded from observation/scoring.
// Coefficients map encounter features to along-track and starboard velocity corrections (m/s).
inline V pair_response(const Contact &i,const Contact &j){
    const V p=j.p-i.p,b=j.v-i.v;
    if(p.sq()>=1200*1200 || p.dot(b)>=0)return {0,0};
    const double t=-p.dot(b)/(b.sq()+1e-8);
    if(t>=120)return {0,0};
    const V c=p+b*t;
    if(c.sq()>=90000)return {0,0};
    V n=i.e.normal();
    double w=(1-t/120)*(1-std::sqrt(c.sq())/300),y=c.dot(n)/150;
    double f[]={1,p.dot(i.e)/800,p.dot(n)/300,b.dot(i.e)/8,b.dot(n)/5,y,std::tanh(y*4),w};
    static constexpr V B[]={
        {-0.003464378626117,-0.0007733086652173},
        {-0.029118644228,0.06470653395251},
        {-0.07241774259716,0.03592158558282},
        {-0.007999714745977,0.01660777650867},
        {-0.03127597237952,0.2475224216974},
        {0.02533338609554,0.01380210926546},
        {0.008722860589819,-0.02637529363367},
        {0.001743482871259,-0.007078014567669},
    };
    V residual{0,0};
    for(int k=0;k<8;k++)residual=residual+B[k]*f[k];
    return (i.e*residual.x+n*residual.y)*w;
}
inline void fitted_response(const std::vector<Contact>& obs,Contact own,Shift* off,int m,
                             int kind,Out& stat,const Row& logged){
    const V u{logged.u,logged.v};
    const Contact original{{logged.px,logged.py},u,u.unit(),logged.L,logged.B,-1};
    std::vector<V> change(m,V{0,0});
    auto moved=[off](int k){return off[k].vel.sq()+off[k].off.sq()>0;};
    for(const auto& a:obs){
        if(a.v.sq()<1)continue;
        Contact base=unshift(a,off);
        V dv{0,0};
        if(logged.age==1001){
            dv=pair_response(a,own)-pair_response(base,original);
            if(dv.sq()>1e-10)stat.trigger++;
        }
        if(kind!=5){
            V indirect{0,0};bool shifted=moved(a.id);
            for(const auto& b:obs)if(a.id!=b.id&&(shifted||moved(b.id))){
                if((a.p-b.p).sq()>=1400*1400)continue;
                indirect=indirect+pair_response(a,b)-pair_response(base,unshift(b,off));
            }
            if(indirect.sq()>1e-8)stat.propagated++;
            dv=dv+indirect;
        }
        change[a.id]=limited(dv*(kind==6?2.:1.),.9);
    }
    for(int i=1;i<m;i++){
        off[i].vel=off[i].vel*.6+change[i]*.4;
        off[i].off=limited(off[i].off+off[i].vel*10,100.);
        stat.shift=max(stat.shift,std::sqrt(off[i].off.sq()));
    }
}
