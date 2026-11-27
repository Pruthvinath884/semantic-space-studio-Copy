import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';

const CATEGORY_HEX = {
  'Emotion & Sentiment': 0xf43f5e,
  'Tone & Formality': 0xa855f7,
  'Technology & AI': 0x06b6d4,
  'Nature & Biology': 0x10b981,
  'Philosophy & Abstraction': 0xf59e0b,
  'Business & Action': 0x3b82f6,
  'Custom Concepts': 0xec4899,
};

export default function SemanticVisualizer3D({ workspace, previewData, onSelectTarget }) {
  const containerRef = useRef(null);
  const [hoveredLabel, setHoveredLabel] = useState(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth || 720;
    const height = 430;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x020617);

    const camera = new THREE.PerspectiveCamera(48, width / height, 0.1, 100);
    let radius = 3.2;
    let theta = 0.7;
    let phi = 1.1;

    const updateCamera = () => {
      camera.position.x = radius * Math.sin(phi) * Math.cos(theta);
      camera.position.y = radius * Math.cos(phi);
      camera.position.z = radius * Math.sin(phi) * Math.sin(theta);
      camera.lookAt(0, 0, 0);
    };
    updateCamera();

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    // Lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.75));
    const dirLight = new THREE.DirectionalLight(0x38bdf8, 0.9);
    dirLight.position.set(4, 6, 4);
    scene.add(dirLight);

    // Reference grid & axes
    const grid = new THREE.GridHelper(2.6, 12, 0x334155, 0x1e293b);
    grid.position.y = -0.85;
    scene.add(grid);

    const axesHelper = new THREE.AxesHelper(1.2);
    scene.add(axesHelper);

    const corpus = workspace?.corpus || [];
    const scale = 2.2;
    const pickables = [];

    corpus.forEach((c) => {
      const [x = 0, y = 0, z = 0] = c.coords_3d || [];
      const geo = new THREE.SphereGeometry(c.is_custom ? 0.048 : 0.036, 16, 16);
      const mat = new THREE.MeshStandardMaterial({
        color: CATEGORY_HEX[c.category] || 0x94a3b8,
        roughness: 0.3,
        metalness: 0.2,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(x * scale, y * scale, z * scale);
      mesh.userData = { label: c.label, category: c.category };
      scene.add(mesh);
      pickables.push(mesh);
    });

    const curr = workspace?.current_snapshot;
    const prev = workspace?.previous_snapshot;
    const preview = previewData?.preview_snapshot;

    if (prev) {
      const [px, py, pz] = prev.coords_3d;
      const pMesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.052, 20, 20),
        new THREE.MeshBasicMaterial({ color: 0x94a3b8, wireframe: true })
      );
      pMesh.position.set(px * scale, py * scale, pz * scale);
      scene.add(pMesh);
    }

    if (curr) {
      const [cx, cy, cz] = curr.coords_3d;
      const cVec = new THREE.Vector3(cx * scale, cy * scale, cz * scale);
      const cMesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.068, 24, 24),
        new THREE.MeshStandardMaterial({
          color: 0x22d3ee,
          emissive: 0x06b6d4,
          emissiveIntensity: 0.7,
        })
      );
      cMesh.position.copy(cVec);
      scene.add(cMesh);

      if (prev) {
        const [px, py, pz] = prev.coords_3d;
        const pVec = new THREE.Vector3(px * scale, py * scale, pz * scale);
        const dir = new THREE.Vector3().subVectors(cVec, pVec);
        const len = dir.length();
        if (len > 0.01) {
          const arrow = new THREE.ArrowHelper(dir.normalize(), pVec, len, 0x22d3ee, 0.12, 0.06);
          scene.add(arrow);
        }
      }

      if (preview) {
        const [vx, vy, vz] = preview.coords_3d;
        const vVec = new THREE.Vector3(vx * scale, vy * scale, vz * scale);
        const vMesh = new THREE.Mesh(
          new THREE.SphereGeometry(0.056, 20, 20),
          new THREE.MeshStandardMaterial({ color: 0xfbbf24, emissive: 0xd97706, emissiveIntensity: 0.6 })
        );
        vMesh.position.copy(vVec);
        scene.add(vMesh);
        const pDir = new THREE.Vector3().subVectors(vVec, cVec);
        if (pDir.length() > 0.01) {
          scene.add(new THREE.ArrowHelper(pDir.normalize(), cVec, pDir.length(), 0xfbbf24, 0.1, 0.05));
        }
      }

      // Tether lines to top-5 nearest neighbors
      const nnIds = new Set((curr.neighbors || []).slice(0, 5).map((n) => n.id));
      corpus
        .filter((c) => nnIds.has(c.id))
        .forEach((c) => {
          const [nx, ny, nz] = c.coords_3d;
          const lineGeo = new THREE.BufferGeometry().setFromPoints([
            cVec,
            new THREE.Vector3(nx * scale, ny * scale, nz * scale),
          ]);
          scene.add(
            new THREE.Line(
              lineGeo,
              new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: 0.35 })
            )
          );
        });
    }

    // Mouse orbit & raycast picking
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();
    let isDragging = false;
    let moved = false;
    let lastX = 0;
    let lastY = 0;

    const dom = renderer.domElement;
    const onDown = (e) => {
      isDragging = true;
      moved = false;
      lastX = e.clientX;
      lastY = e.clientY;
    };
    const onMove = (e) => {
      const rect = dom.getBoundingClientRect();
      mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      if (isDragging) {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
        theta -= dx * 0.008;
        phi = Math.max(0.2, Math.min(Math.PI - 0.2, phi - dy * 0.008));
        lastX = e.clientX;
        lastY = e.clientY;
        updateCamera();
      } else {
        raycaster.setFromCamera(mouse, camera);
        const hits = raycaster.intersectObjects(pickables);
        if (hits.length > 0) {
          const ud = hits[0].object.userData;
          setHoveredLabel(`${ud.label} (${ud.category})`);
          dom.style.cursor = 'pointer';
        } else {
          setHoveredLabel(null);
          dom.style.cursor = 'grab';
        }
      }
    };
    const onUp = () => {
      if (!moved) {
        raycaster.setFromCamera(mouse, camera);
        const hits = raycaster.intersectObjects(pickables);
        if (hits.length > 0 && onSelectTarget) {
          onSelectTarget(hits[0].object.userData.label);
        }
      }
      isDragging = false;
    };
    const onWheel = (e) => {
      e.preventDefault();
      radius = Math.max(1.2, Math.min(7.0, radius + e.deltaY * 0.002));
      updateCamera();
    };

    dom.addEventListener('mousedown', onDown);
    dom.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    dom.addEventListener('wheel', onWheel, { passive: false });

    let animId;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      if (!isDragging) {
        theta += 0.0014;
        updateCamera();
      }
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(animId);
      dom.removeEventListener('mousedown', onDown);
      dom.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      dom.removeEventListener('wheel', onWheel);
      renderer.dispose();
    };
  }, [workspace, previewData]);

  return (
    <div className="relative rounded-2xl overflow-hidden border border-slate-800 bg-slate-950">
      <div ref={containerRef} className="w-full h-[430px]" />
      <div className="absolute top-3 left-3 px-2.5 py-1 rounded-lg bg-slate-900/90 border border-slate-700 text-[11px] text-slate-300 pointer-events-none">
        3D PCA Manifold (PC1 × PC2 × PC3) · Drag to orbit · Scroll to zoom · Click sphere to target
      </div>
      {hoveredLabel && (
        <div className="absolute bottom-3 left-3 px-3 py-1.5 rounded-lg bg-slate-900/95 border border-cyan-500/50 text-xs font-medium text-cyan-300 pointer-events-none">
          {hoveredLabel}
        </div>
      )}
    </div>
  );
}
