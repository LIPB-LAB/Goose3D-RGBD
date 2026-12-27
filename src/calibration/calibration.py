"""Shared-face bundle adjustment. Camera 38 defines the reference frame."""
import copy
import cv2
import numpy as np
from scipy.optimize import least_squares

DEVICES = ("38", "D7", "49", "RF")
def record_points(record, model):
    obs = record['observations']
    # The existing BA converts object and image points to float32 at loading.
    # Reproduce that rounding before evaluating the stored double-precision poses.
    obj = np.asarray([model[int(o['tag_id'])]['corners'][int(o['corner_idx'])] for o in obs], np.float32).astype(float)
    img = np.asarray([[o['u'], o['v']] for o in obs], np.float32).astype(float)
    return obj, img


class ActiveRigBA:
    def __init__(self, records, marker_model, training):
        self.names=training['train_captures'];self.frames=[];self.offsets={};start=[];low=[];high=[]
        for d in DEVICES:
            p=training['intrinsics'][d];size=next(r for r in records if r['device']==d)
            self.offsets['k',d]=len(start);start.extend(p[:6]);w,h=size['width'],size['height']
            low.extend([.2*w,.2*h,-w,-h,-1,-1]);high.extend([5*w,5*h,2*w,2*h,1,1])
        for d in DEVICES:
            if d=='38':continue
            T=np.asarray(training['T_cam_rig'][d]);self.offsets['e',d]=len(start)
            start.extend(np.r_[cv2.Rodrigues(T[:3,:3])[0].ravel(),T[:3,3]]);low.extend([-np.inf]*6);high.extend([np.inf]*6)
        for name in self.names:
            T=np.asarray(training['cube_T_rig'][name]);self.offsets['b',name]=len(start)
            start.extend(np.r_[cv2.Rodrigues(T[:3,:3])[0].ravel(),T[:3,3]]);low.extend([-np.inf]*6);high.extend([np.inf]*6)
        for r in records:
            if r['capture'] not in self.names:continue
            obj,img=record_points(r,marker_model);self.frames.append((r['device'],r['capture'],obj,img))
        self.x0=np.array(start);self.bounds=(np.array(low),np.array(high));self.cached_x=None

    def evaluate(self,x):
        if self.cached_x is not None and np.array_equal(x,self.cached_x):return self.cached_result
        count=sum(len(t[2]) for t in self.frames);res=np.empty(2*count);J=np.zeros((2*count,len(x)));row=0
        for d,name,obj,img in self.frames:
            ki=self.offsets['k',d];bi=self.offsets['b',name];k=x[ki:ki+6];b=x[bi:bi+6]
            Rb,dRb=cv2.Rodrigues(b[:3]);rig=obj@Rb.T+b[3:]
            if d=='38':Re=np.eye(3);camera=rig
            else:
                ei=self.offsets['e',d];e=x[ei:ei+6];Re,dRe=cv2.Rodrigues(e[:3]);camera=rig@Re.T+e[3:]
            K=np.array([[k[0],0,k[2]],[0,k[1],k[3]],[0,0,1.]])
            pred,jp=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),K,np.r_[k[4:6],0,0,0])
            n=len(obj);sl=slice(row,row+2*n);res[sl]=(pred.reshape(-1,2)-img).ravel()
            J[sl,ki:ki+6]=jp[:,6:12]
            Jpoint=jp[:,3:6].reshape(n,2,3)
            db=np.stack([obj@dRb[i].reshape(3,3).T@Re.T for i in range(3)],axis=-1)
            J[sl,bi:bi+3]=np.einsum('nij,njk->nik',Jpoint,db).reshape(2*n,3)
            J[sl,bi+3:bi+6]=np.einsum('nij,jk->nik',Jpoint,Re).reshape(2*n,3)
            if d!='38':
                de=np.stack([rig@dRe[i].reshape(3,3).T for i in range(3)],axis=-1)
                J[sl,ei:ei+3]=np.einsum('nij,njk->nik',Jpoint,de).reshape(2*n,3)
                J[sl,ei+3:ei+6]=Jpoint.reshape(2*n,3)
            row+=2*n
        self.cached_x=x.copy();self.cached_result=(res,J)
        return res,J

    def residual(self,x):return self.evaluate(x)[0].copy()
    def jacobian(self,x):return self.evaluate(x)[1].copy()

    def check_jacobian(self):
        J=self.jacobian(self.x0);errors=[]
        for j in [0,4,6,24,27,42,45,60,77]:
            if j>=len(self.x0):continue
            eps=1e-6*max(1,abs(self.x0[j]));a=self.x0.copy();b=a.copy();a[j]+=eps;b[j]-=eps
            finite=(self.residual(a)-self.residual(b))/(2*eps)
            err=float(np.linalg.norm(finite-J[:,j])/max(1.,np.linalg.norm(finite)))
            errors.append(dict(parameter=j,relative_l2_error=err));assert err<1e-5,errors[-1]
        return errors

    def export(self,x,old):
        result=dict(old);intr={};ext={'38':np.eye(4).tolist()};boards={}
        for d in DEVICES:
            p=x[self.offsets['k',d]:self.offsets['k',d]+6];intr[d]=np.r_[p,0,0,0].tolist()
            if d!='38':
                p=x[self.offsets['e',d]:self.offsets['e',d]+6];T=np.eye(4);T[:3,:3]=cv2.Rodrigues(p[:3])[0];T[:3,3]=p[3:];ext[d]=T.tolist()
        for name in self.names:
            p=x[self.offsets['b',name]:self.offsets['b',name]+6];T=np.eye(4);T[:3,:3]=cv2.Rodrigues(p[:3])[0];T[:3,3]=p[3:];boards[name]=T.tolist()
        result.update(intrinsics=intr,T_cam_rig=ext,cube_T_rig=boards)
        return result


class FaceRigBA(ActiveRigBA):
    def __init__(self,records,model,training):
        super().__init__(records,model,training)
        self.model=model
        self.faces=sorted({m['face'] for m in model.values()}-{'front'})
        self.anchors={f:np.mean([np.mean(m['corners'],axis=0) for m in model.values() if m['face']==f],axis=0) for f in self.faces}
        self.labels=[np.array([model[int(o['tag_id'])]['face'] for o in r['observations']]) for r in records if r['capture'] in self.names]
        self.scales=np.r_[np.full(3,np.deg2rad(2.)),np.full(3,.005)]
        for f in self.faces:
            self.offsets['f',f]=len(self.x0)
            self.x0=np.r_[self.x0,np.zeros(6)]
            self.bounds=(np.r_[self.bounds[0],np.full(6,-np.inf)],np.r_[self.bounds[1],np.full(6,np.inf)])

    def evaluate(self,x):
        if self.cached_x is not None and np.array_equal(x,self.cached_x):return self.cached_result
        count=sum(len(t[2]) for t in self.frames)
        res=np.empty(2*count+6*len(self.faces));J=np.zeros((len(res),len(x)));row=0
        for (d,name,obj,img),labels in zip(self.frames,self.labels):
            pts=obj.copy();derivatives={}
            for face in self.faces:
                mask=labels==face
                if not np.any(mask):continue
                fi=self.offsets['f',face];p=x[fi:fi+6];Rf,dRf=cv2.Rodrigues(p[:3]);local=obj[mask]-self.anchors[face]
                pts[mask]=local@Rf.T+self.anchors[face]+p[3:]
                derivatives[face]=(mask,np.stack([local@dRf[i].reshape(3,3).T for i in range(3)],axis=-1))
            ki=self.offsets['k',d];bi=self.offsets['b',name];k=x[ki:ki+6];b=x[bi:bi+6]
            Rb,dRb=cv2.Rodrigues(b[:3]);rig=pts@Rb.T+b[3:]
            if d=='38':Re=np.eye(3);camera=rig
            else:
                ei=self.offsets['e',d];e=x[ei:ei+6];Re,dRe=cv2.Rodrigues(e[:3]);camera=rig@Re.T+e[3:]
            K=np.array([[k[0],0,k[2]],[0,k[1],k[3]],[0,0,1.]])
            pred,jp=cv2.projectPoints(camera,np.zeros(3),np.zeros(3),K,np.r_[k[4:6],0,0,0])
            n=len(obj);sl=slice(row,row+2*n);res[sl]=(pred.reshape(-1,2)-img).ravel();J[sl,ki:ki+6]=jp[:,6:12]
            Jpoint=jp[:,3:6].reshape(n,2,3)
            db=np.stack([pts@dRb[i].reshape(3,3).T@Re.T for i in range(3)],axis=-1)
            J[sl,bi:bi+3]=np.einsum('nij,njk->nik',Jpoint,db).reshape(2*n,3)
            J[sl,bi+3:bi+6]=np.einsum('nij,jk->nik',Jpoint,Re).reshape(2*n,3)
            if d!='38':
                de=np.stack([rig@dRe[i].reshape(3,3).T for i in range(3)],axis=-1)
                J[sl,ei:ei+3]=np.einsum('nij,njk->nik',Jpoint,de).reshape(2*n,3)
                J[sl,ei+3:ei+6]=Jpoint.reshape(2*n,3)
            for face,(mask,df) in derivatives.items():
                fi=self.offsets['f',face];chain=Re@Rb
                df_cam=np.einsum('ij,njk->nik',chain,df)
                block=np.zeros((n,2,6));block[mask,:,:3]=np.einsum('nij,njk->nik',Jpoint[mask],df_cam)
                block[mask,:,3:]=np.einsum('nij,jk->nik',Jpoint[mask],chain)
                J[sl,fi:fi+6]=block.reshape(2*n,6)
            row+=2*n
        for face in self.faces:
            fi=self.offsets['f',face];res[row:row+6]=x[fi:fi+6]/self.scales*2.
            J[row:row+6,fi:fi+6]=np.diag(2./self.scales);row+=6
        self.cached_x=x.copy();self.cached_result=(res,J);return res,J

    def corrected_model(self,x):
        result=copy.deepcopy(self.model)
        for m in result.values():
            f=m['face']
            if f not in self.faces:continue
            fi=self.offsets['f',f];p=x[fi:fi+6];R=cv2.Rodrigues(p[:3])[0]
            m['corners']=(np.asarray(m['corners'])-self.anchors[f])@R.T+self.anchors[f]+p[3:]
        return result

    def export(self,x,old):
        result=super().export(x,old);adjustments={}
        for f in self.faces:
            fi=self.offsets['f',f];p=x[fi:fi+6]
            adjustments[f]=dict(rvec_rad=p[:3].tolist(),tvec_m=p[3:].tolist(),
                rotation_deg=float(np.degrees(np.linalg.norm(p[:3]))),translation_mm=float(np.linalg.norm(p[3:])*1000),anchor_m=self.anchors[f].tolist())
        result['face_adjustments']=adjustments;return result

    def check_all_jacobian(self):
        # Nonzero face rotations exercise the derivative, not only the origin.
        x=self.x0.copy()
        for f in self.faces:
            i=self.offsets['f',f];x[i:i+6]=[.001,-.002,.003,.0002,-.0003,.0001]
        J=self.jacobian(x);checks=[]
        for j in range(len(x)):
            eps=1e-6*max(1.,abs(x[j]));a=x.copy();b=x.copy();a[j]+=eps;b[j]-=eps
            fd=(self.residual(a)-self.residual(b))/(2*eps)
            error=float(np.linalg.norm(fd-J[:,j])/max(1.,np.linalg.norm(fd)))
            assert error<2e-5,(j,error)
            checks.append(dict(parameter=j,relative_l2_error=error))
        return checks



def solve(records, model, training):
    """Return the fitted state and SciPy diagnostics. Check success before use."""
    problem = FaceRigBA(records, model, training)
    result = least_squares(problem.residual, problem.x0, jac=problem.jacobian,
        bounds=problem.bounds, x_scale='jac', loss='soft_l1', f_scale=1.5,
        method='trf', tr_solver='exact', max_nfev=1000)
    return problem.export(result.x, training), result
