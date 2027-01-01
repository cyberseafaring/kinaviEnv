// Candidate continuations for receding-horizon control. No future report access.
// Output [batch,6,3,8]: gaps by window, chart margin, terminal x,y, forward progress, rotation.
extern "C" void preview(int n,int m,int t,const int* ids,const Hull* hull,const Row* tr,const unsigned char* maps,
        const Ship* q,const Shift* shifts,const int* live,int variant,float* result){
    std::vector<Contact> obs;
    for(int i=0;i<n;i++) if(live[i]){
        int j=ids[i];Hull h=hull[j];Ship s=q[i];
        visible(obs,tr+(j*19+t)*m,shifts+i*m,m);
        auto g=maps+j*161*181;
        int H=min(18-t,variant==1?8:14);
        // Drop distant tracks before evaluating the branches. Use only current target velocity.
        obs.erase(std::remove_if(obs.begin(),obs.end(),[&](const Contact& c){
            V p=c.p-position(s),v=c.v-velocity(s);
            double tau=std::clamp(-p.dot(v)/(v.sq()+1e-8),0.,10.*H);
            return p.sq()>2200*2200||(p+v*tau).sq()>800*800;
        }),obs.end());
        for(int a=0;a<6;a++){
            float* base=result+((i*6+a)*3)*8;
            for(int b=0;b<3;b++){
                float* o=base+8*b;
                int hold=variant==1||a%3==1?H:(b==0?2:b==1?5:8);
                if(b>0&&(variant==1||a%3==1||H<=(b==1?2:5))){
                    std::copy_n(o-8,8,o);continue;
                }
                Ship z=s;
                double gapwin[]={400,400,400},margin=250;
                for(int k=0;k<H;k++){
                    // Return the heading setpoint to its original value after the pulse.
                    double course=k<hold?angle(a):0;
                    for(int sub=1;sub<=2;sub++){
                        for(int r=0;r<5;r++)z=step(z,h,1,course,power(a),false);
                        V p=position(z),e=heading(z.h);
                        margin=min(margin,shore(g,p,e,h.L,h.B));
                        int w=k<4?0:k<9?1:2;
                        for(const auto& c:obs){
                            V rel=c.p+c.v*(10*k+5*sub)-p;
                            if(rel.sq()<650*650)gapwin[w]=min(gapwin[w],gap(rel,e,h.L,h.B,c.e,c.L,c.B));
                        }
                    }
                }
                for(int k=0;k<3;k++)o[k]=gapwin[k];
                o[3]=margin;o[4]=z.x/(h.ref*(t+H)*10);o[5]=z.y;
                o[6]=(z.x-s.x)/(h.ref*10*H);o[7]=z.h;
            }
        }
    }
}
