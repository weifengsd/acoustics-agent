"""Bilinear Rayleigh continuation for complex symmetric depth operators."""
import numpy as np
from scipy.linalg import solve_banded


def _action(diagonal,off,vector):
    result=diagonal*vector
    result[:-1]+=off*vector[1:]
    result[1:]+=off*vector[:-1]
    return result


def _gaps(roots):
    gaps=np.full(len(roots),np.inf)
    for index in range(len(roots)):
        if index:
            gaps[index]=min(gaps[index],float(np.min(abs(roots[index]-roots[:index]))))
        if index+1<len(roots):
            gaps[index]=min(gaps[index],float(np.min(abs(roots[index]-roots[index+1:]))))
    return gaps


def continue_complex_depth(diagonal,off,imaginary,roots,vectors,*,steps,tolerance,max_iterations,detour):
    """Track real-seed branches; refuse unresolved, duplicate or large jumps.

    Vectors are columns in mass-scaled coordinates. Products use transpose,
    not conjugate transpose. No dense square matrix or spectral phase fit is
    used. A caller-supplied halo branch protects the retained lower edge.
    """
    roots=np.asarray(roots,complex).copy();vectors=np.asarray(vectors,complex).copy()
    common=float(np.mean(imaginary));variation=imaginary-common
    roots+=1j*common
    iterations=np.zeros(len(roots),dtype=int)
    maximum_residual=0.;maximum_jump=0.
    for step in range(1,steps+1):
        fraction=step/steps
        path=1.+0j if step==steps else fraction+1j*detour*np.sin(np.pi*fraction)
        current=diagonal+1j*(common+path*variation)
        previous=roots.copy();gaps=_gaps(previous)
        for index in range(len(roots)):
            vector=vectors[:,index].copy()
            norm=np.linalg.norm(vector)
            vector/=norm
            for iteration in range(max_iterations+1):
                bilinear=np.dot(vector,vector)
                if abs(bilinear)<1e-10:
                    raise FloatingPointError("Complex depth eigenvector is nearly self-orthogonal; exceptional point unresolved")
                action=_action(current,off,vector)
                root=np.dot(vector,action)/bilinear
                residual=float(np.linalg.norm(action-root*vector)/(max(1.,abs(root))*np.linalg.norm(vector)))
                if residual<=tolerance:break
                if iteration==max_iterations:
                    raise RuntimeError(f"Complex depth eigenpair failed to converge (branch={index}, step={step}, residual={residual:.6g})")
                band=np.zeros((3,len(current)),complex)
                band[1]=current-root;band[0,1:]=off;band[2,:-1]=off
                try:
                    update=solve_banded((1,1),band,vector,overwrite_ab=True,check_finite=False)
                except np.linalg.LinAlgError as error:
                    raise RuntimeError("Complex depth shifted inverse solve is singular before convergence") from error
                if not np.isfinite(update).all() or np.linalg.norm(update)==0:
                    raise FloatingPointError("Complex depth inverse iteration returned a nonfinite or zero vector")
                vector=update/np.linalg.norm(update)
            jump=float(abs(root-previous[index])/gaps[index])
            if jump>.45:
                raise RuntimeError(f"Complex depth continuation step is too large (branch={index}, gap fraction={jump:.6g}); increase closed_complex_steps")
            roots[index]=root
            vectors[:,index]=vector/np.sqrt(np.dot(vector,vector))
            iterations[index]+=iteration
            maximum_residual=max(maximum_residual,residual);maximum_jump=max(maximum_jump,jump)
        separations=_gaps(roots)/np.maximum(1.,abs(roots))
        if np.any(separations<1e-9):
            raise FloatingPointError("Complex depth continuation produced duplicate or unresolved eigenvalues")
    residuals=[];conditioning=[]
    current=diagonal+1j*imaginary
    for root,vector in zip(roots,vectors.T):
        residuals.append(float(np.linalg.norm(_action(current,off,vector)-root*vector)/(max(1.,abs(root))*np.linalg.norm(vector))))
        conditioning.append(float(np.vdot(vector,vector).real/abs(np.dot(vector,vector))))
    if max(residuals)>tolerance:
        raise RuntimeError("Complex depth final residual exceeds closed_eigen_tolerance")
    gram=vectors.T@vectors
    gram_error=float(np.max(abs(gram-np.eye(len(roots)))))
    if gram_error>max(1e-7,100*tolerance):
        raise RuntimeError("Complex depth bilinear orthogonality is unresolved")
    return roots,vectors,{"complex_steps":steps,"closed_complex_detour":detour,"closed_eigen_tolerance":tolerance,"maximum_iterations":int(np.max(iterations)),
        "maximum_step_residual":maximum_residual,"final_residuals":residuals,"eigenvalue_condition_estimates":conditioning,
        "maximum_gap_fraction":maximum_jump,"bilinear_gram_max_error":gram_error,
        "selection":"real-seed depth branches continued through imaginary potential; no full complex-spectrum claim"}
