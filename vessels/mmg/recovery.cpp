// One decision at the candidate setpoint, then return to the initial heading
// and trim rpm. This is an observation probe, never an extra action.
extern "C" void recovery(int n,int m,int t,const int* ids,const Hull* hull,const Row* tr,
    const unsigned char* maps,const Ship* q,const Shift* shifts,const int* live,float* result){
    std::vector<Contact> obs;
    for(int i=0;i<n;i++) if(live[i]){
        int j=ids[i];
        const Hull &h=hull[j];
        const Row *row=tr+(j*19+t)*m;
        visible(obs,row,shifts+i*m,m);
        const auto *g=maps+j*161*181;
        const double horizon=10.*(18-t);
        obs.erase(std::remove_if(obs.begin(),obs.end(),[&](const Contact& c){
            V p=c.p-position(q[i]),v=c.v-velocity(q[i]);
            double tau=std::clamp(-p.dot(v)/(v.sq()+1e-8),0.,horizon);
            return p.sq()>2200*2200||(p+v*tau).sq()>800*800;
        }),obs.end());
        for(int a=0;a<6;a++){
            Ship s=q[i];
            double margin=250,dist=400,when=0,side=0,along=0,cross=0,age=0;
            for(int k=5;k<=horizon;k+=5){
                for(int sub=0;sub<5;sub++)s=step(s,h,1, k<=10?angle(a):0.,k<=10?power(a):1.,false);
                V p=position(s),e=heading(s.h);
                margin=min(margin,shore(g,p,e,h.L,h.B));
                for(const auto &c:obs){
                    V d=c.p+c.v*k-p;
                    if(d.sq()>650*650)continue;
                    double clearance=gap(d,e,h.L,h.B,c.e,c.L,c.B);
                    if(clearance<dist){
                        dist=clearance;when=k;side=d.y;
                        along=c.v.x;cross=c.v.y;age=row[c.id].age;
                    }
                }
            }
            float *z=result+(6*i+a)*10;
            z[0]=dist;z[1]=margin;z[2]=s.x/(h.ref*180);z[3]=s.y;z[4]=s.h;
            z[5]=when;z[6]=side;z[7]=along;z[8]=cross;z[9]=age;
        }
    }
}
