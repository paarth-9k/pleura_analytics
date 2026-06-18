import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import { Upload, Activity, AlertCircle, ShieldCheck, Stethoscope, FileText, Download, RefreshCw } from 'lucide-react';
import html2canvas from 'html2canvas';
import { jsPDF } from 'jspdf';

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [isGeneratingPDF, setIsGeneratingPDF] = useState(false);

  const imgRef = useRef(null);
  const canvasRef = useRef(null);
  const reportRef = useRef(null); // Used to target the area for PDF snapshot

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResults(null);
      setError(null);
    }
  };

  const analyzeXray = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await axios.post('http://127.0.0.1:8080/api/v1/predict/xray', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setResults(response.data);
    } catch (err) {
      setError(err.response?.data?.message || "Connection to diagnostic engine failed. Please verify local server is active.");
    } finally {
      setLoading(false);
    }
  };

  // --------------------------------------------------------------------------
  // Feature 1: Reset Dashboard
  // --------------------------------------------------------------------------
  const handleReset = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setResults(null);
    setError(null);
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
  };

  // --------------------------------------------------------------------------
  // Feature 2: PDF Generator
  // --------------------------------------------------------------------------
  const generatePDF = async () => {
    if (!reportRef.current) return;
    setIsGeneratingPDF(true);
    
    try {
      // Temporarily hide UI elements we don't want in the PDF (like buttons)
      const actionButtons = document.getElementById('report-actions');
      if (actionButtons) actionButtons.style.display = 'none';

      // Take a high-res snapshot of the report div
      const canvas = await html2canvas(reportRef.current, {
        scale: 2, // 2x scale for higher resolution text/images
        useCORS: true,
        backgroundColor: '#F8FAFC' 
      });
      
      const imgData = canvas.toDataURL('image/png');
      
      // Calculate A4 dimensions
      const pdf = new jsPDF('p', 'mm', 'a4');
      const pdfWidth = pdf.internal.pageSize.getWidth();
      const pdfHeight = (canvas.height * pdfWidth) / canvas.width;
      
      // Add the image to the PDF
      pdf.addImage(imgData, 'PNG', 0, 10, pdfWidth, pdfHeight);
      pdf.save(`Pleura_Report_${new Date().toISOString().split('T')[0]}.pdf`);

      // Restore UI elements
      if (actionButtons) actionButtons.style.display = 'flex';
    } catch (err) {
      console.error("PDF Generation failed", err);
      alert("Failed to generate PDF report.");
    } finally {
      setIsGeneratingPDF(false);
    }
  };

  // --------------------------------------------------------------------------
  // The Clinical Synthesis Engine
  // --------------------------------------------------------------------------
  const generateClinicalSummary = (data) => {
    if (!data) return "";
    
    const isNormal = data.classification.result === "Normal";
    const trueConfidence = isNormal 
      ? (100 - data.classification.pneumonia_probability).toFixed(1) 
      : data.classification.pneumonia_probability;

    if (isNormal) {
      return `With a ${trueConfidence}% confidence index, the neural network detected no significant pulmonary opacities, consolidations, or interstitial infiltrates. The lung fields appear radiographically clear. Routine clinical correlation is recommended to rule out non-radiographic etiologies.`;
    }

    const boxes = data.object_detection.count;
    const polygons = data.segmentation.detected_regions;
    
    let severity = "mild to moderate";
    if (trueConfidence > 85 || boxes >= 2 || polygons >= 3) {
      severity = "significant";
    }

    return `High-probability localized opacities detected (AI Confidence: ${trueConfidence}%). The inference engine identified ${boxes} primary region(s) of interest, mapping to ${polygons} distinct morphological segments. The spatial distribution suggests a ${severity} pulmonary consolidation consistent with pneumonia. Immediate secondary review by an attending radiologist is strongly recommended.`;
  };

  // --------------------------------------------------------------------------
  // The Rendering Engine (Canvas Mapping)
  // --------------------------------------------------------------------------
  useEffect(() => {
    if (results && imgRef.current && canvasRef.current) {
      const img = imgRef.current;
      const canvas = canvasRef.current;
      const ctx = canvas.getContext('2d');

      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (results.classification.result === "Pneumonia Detected") {
        if (results.segmentation?.polygons) {
          ctx.fillStyle = 'rgba(3, 105, 161, 0.35)'; 
          ctx.strokeStyle = '#0369A1';
          ctx.lineWidth = 3;

          results.segmentation.polygons.forEach(polygon => {
            if (polygon.length > 0) {
              ctx.beginPath();
              ctx.moveTo(polygon[0].x, polygon[0].y);
              for (let i = 1; i < polygon.length; i++) {
                ctx.lineTo(polygon[i].x, polygon[i].y);
              }
              ctx.closePath();
              ctx.fill();
              ctx.stroke();
            }
          });
        }

        if (results.object_detection?.boxes) {
          ctx.strokeStyle = '#BE123C'; 
          ctx.lineWidth = 4;
          const fontSize = Math.max(16, Math.floor(img.naturalWidth * 0.025)); 
          ctx.font = `bold ${fontSize}px "Inter", sans-serif`;

          results.object_detection.boxes.forEach(box => {
            const width = box.xmax - box.xmin;
            const height = box.ymax - box.ymin;
            
            ctx.strokeRect(box.xmin, box.ymin, width, height);
            
            const label = `Infection: ${box.conf}%`;
            const textWidth = ctx.measureText(label).width;
            ctx.fillStyle = '#BE123C';
            ctx.fillRect(box.xmin, box.ymin - (fontSize + 10), textWidth + 10, fontSize + 10);
            
            ctx.fillStyle = '#FFFFFF';
            ctx.fillText(label, box.xmin + 5, box.ymin - 8);
          });
        }
      }
    }
  }, [results]);

  return (
    <div style={{ minHeight: '100vh', backgroundColor: '#F8FAFC', color: '#0F172A', fontFamily: '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif', padding: '3rem 2rem' }}>
      
      <header style={{ maxWidth: '1200px', margin: '0 auto 3rem auto', display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid #E2E8F0', paddingBottom: '1.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
          <Stethoscope size={36} color="#0369A1" strokeWidth={1.5} /> 
          <div>
            <h1 style={{ margin: 0, fontSize: '1.85rem', fontWeight: '500', letterSpacing: '-0.5px', color: '#0F172A' }}>
              <strong>Pleura</strong> Analytics
            </h1>
            <p style={{ margin: '0.2rem 0 0 0', color: '#64748B', fontSize: '0.85rem', textTransform: 'uppercase', letterSpacing: '1.5px', fontWeight: '500' }}>
              Diagnostic Inference Engine
            </p>
          </div>
        </div>

        {/* Global Reset Button */}
        {(previewUrl || results) && (
          <button 
            onClick={handleReset}
            style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', padding: '0.75rem 1.25rem', backgroundColor: '#FFFFFF', color: '#64748B', border: '1px solid #CBD5E1', borderRadius: '6px', fontSize: '0.9rem', fontWeight: '600', cursor: 'pointer', transition: 'all 0.2s' }}
          >
            <RefreshCw size={16} /> New Patient
          </button>
        )}
      </header>

      {/* The `ref={reportRef}` wraps the grid so the PDF captures both the image and the text side-by-side */}
      <div ref={reportRef} style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '3rem', maxWidth: '1200px', margin: '0 auto', padding: '1rem' }}>
        
        {/* Left Column: Upload & Canvas Viewer */}
        <section style={{ backgroundColor: '#FFFFFF', padding: '2.5rem', borderRadius: '8px', boxShadow: '0 4px 6px -1px rgba(0, 0, 0, 0.05)', border: '1px solid #E2E8F0' }}>
          <h2 style={{ marginTop: 0, fontSize: '1.25rem', fontWeight: '600', color: '#0F172A', marginBottom: '1.5rem' }}>
            Patient Scan Input
          </h2>
          
          {!previewUrl && (
            <div style={{ position: 'relative', marginBottom: '1.5rem' }}>
              <input type="file" accept="image/jpeg, image/png" onChange={handleFileChange} style={{ width: '100%', padding: '1.5rem', backgroundColor: '#F8FAFC', border: '1px dashed #CBD5E1', borderRadius: '6px', color: '#64748B', cursor: 'pointer' }} />
            </div>
          )}

          {previewUrl && (
            <div style={{ textAlign: 'center', animation: 'fadeIn 0.5s ease-in' }}>
              <div style={{ position: 'relative', display: 'inline-block', maxWidth: '100%' }}>
                <img ref={imgRef} src={previewUrl} alt="X-Ray Preview" style={{ display: 'block', maxWidth: '100%', maxHeight: '500px', border: '1px solid #E2E8F0', borderRadius: '4px' }} />
                <canvas ref={canvasRef} style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', pointerEvents: 'none', borderRadius: '4px' }} />
              </div>

              {!results && (
                <button onClick={analyzeXray} disabled={loading} style={{ marginTop: '2rem', width: '100%', padding: '1rem', backgroundColor: loading ? '#94A3B8' : '#0369A1', color: '#FFFFFF', border: 'none', borderRadius: '6px', fontSize: '1rem', fontWeight: '600', cursor: loading ? 'wait' : 'pointer', transition: 'background 0.2s' }}>
                  {loading ? 'Processing Tensor Pipeline...' : 'Execute Analysis'}
                </button>
              )}
            </div>
          )}
        </section>

        {/* Right Column: Results */}
        <section style={{ backgroundColor: '#FFFFFF', padding: '2.5rem', borderRadius: '8px', boxShadow: '0 4px 6px -1px rgba(0, 0, 0, 0.05)', border: '1px solid #E2E8F0', display: 'flex', flexDirection: 'column', position: 'relative' }}>
          
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: '1.5rem' }}>
            <h2 style={{ margin: 0, fontSize: '1.25rem', fontWeight: '600', color: '#0F172A', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Activity size={20} strokeWidth={2} color="#0369A1" /> Inference Report
            </h2>

            {/* Export PDF Button */}
            {results && (
              <div id="report-actions">
                <button 
                  onClick={generatePDF} 
                  disabled={isGeneratingPDF}
                  style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', padding: '0.5rem 1rem', backgroundColor: '#F1F5F9', color: '#0369A1', border: '1px solid #E2E8F0', borderRadius: '6px', fontSize: '0.85rem', fontWeight: '600', cursor: isGeneratingPDF ? 'wait' : 'pointer' }}
                >
                  <Download size={16} />
                  {isGeneratingPDF ? 'Compiling...' : 'Export PDF'}
                </button>
              </div>
            )}
          </div>

          {error && (
            <div style={{ backgroundColor: '#FEF2F2', border: '1px solid #FECACA', padding: '1rem', borderRadius: '6px', color: '#991B1B', display: 'flex', gap: '0.5rem', fontSize: '0.9rem', fontWeight: '500' }}>
              <AlertCircle size={18} /> {error}
            </div>
          )}

          {!results && !error && !loading && (
            <div style={{ color: '#94A3B8', textAlign: 'center', margin: 'auto 0', fontSize: '0.95rem', fontWeight: '500', padding: '3rem 0' }}>
              Awaiting scan input for analysis.
            </div>
          )}

          {loading && (
            <div style={{ color: '#64748B', textAlign: 'center', margin: 'auto 0', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1rem', padding: '3rem 0' }}>
              <Activity className="animate-pulse" size={32} strokeWidth={1.5} color="#0369A1" />
              <span style={{ fontSize: '0.9rem', fontWeight: '500' }}>Running AttentionResNet, YOLOv8, and U-Net...</span>
            </div>
          )}

          {results && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem', animation: 'fadeIn 0.5s ease-in' }}>
              
              <div style={{ padding: '1.5rem', borderRadius: '6px', backgroundColor: results.classification.result === "Normal" ? '#F0FDF4' : '#FEF2F2', border: `1px solid ${results.classification.result === "Normal" ? '#BBF7D0' : '#FECACA'}` }}>
                <h3 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '1.25rem', color: results.classification.result === "Normal" ? '#166534' : '#991B1B' }}>
                  {results.classification.result === "Normal" ? <ShieldCheck size={24} /> : <AlertCircle size={24} />} 
                  {results.classification.result}
                </h3>
                <p style={{ margin: '0.5rem 0 0 2rem', fontSize: '0.95rem', color: results.classification.result === "Normal" ? '#15803D' : '#B91C1C', fontWeight: '500' }}>
                  Model Confidence: <strong>
                    {results.classification.result === "Normal" 
                      ? (100 - results.classification.pneumonia_probability).toFixed(1) 
                      : results.classification.pneumonia_probability}%
                  </strong>
                </p>
              </div>

              {results.classification.result === "Pneumonia Detected" && (
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>
                  <div style={{ padding: '1.5rem', backgroundColor: '#F8FAFC', borderRadius: '6px', border: '1px solid #E2E8F0' }}>
                    <h4 style={{ margin: '0 0 0.25rem 0', color: '#64748B', fontSize: '0.85rem', textTransform: 'uppercase', letterSpacing: '1px' }}>YOLOv8 Detection</h4>
                    <p style={{ margin: 0, fontSize: '1.75rem', fontWeight: '700', color: '#0F172A' }}>{results.object_detection.count} <span style={{fontSize: '1rem', fontWeight: '500', color: '#64748B'}}>Regions</span></p>
                  </div>
                  <div style={{ padding: '1.5rem', backgroundColor: '#F8FAFC', borderRadius: '6px', border: '1px solid #E2E8F0' }}>
                    <h4 style={{ margin: '0 0 0.25rem 0', color: '#64748B', fontSize: '0.85rem', textTransform: 'uppercase', letterSpacing: '1px' }}>U-Net Segmentation</h4>
                    <p style={{ margin: 0, fontSize: '1.75rem', fontWeight: '700', color: '#0F172A' }}>{results.segmentation.detected_regions} <span style={{fontSize: '1rem', fontWeight: '500', color: '#64748B'}}>Polygons</span></p>
                  </div>
                </div>
              )}

              <div style={{ backgroundColor: '#F8FAFC', padding: '1.5rem', borderRadius: '6px', border: '1px solid #E2E8F0' }}>
                <h4 style={{ margin: '0 0 0.75rem 0', display: 'flex', alignItems: 'center', gap: '0.5rem', color: '#0F172A', fontSize: '1rem', fontWeight: '600' }}>
                  <FileText size={18} color="#0369A1" /> Automated Clinical Synthesis
                </h4>
                <p style={{ margin: 0, color: '#334155', fontSize: '0.95rem', lineHeight: '1.6' }}>
                  {generateClinicalSummary(results)}
                </p>
              </div>

            </div>
          )}
        </section>
      </div>
    </div>
  );
}