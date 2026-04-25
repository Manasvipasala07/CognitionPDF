document.addEventListener('DOMContentLoaded', () => {
    let cy = cytoscape({
        container: document.getElementById('cy'),
        style: [
            {
                selector: 'node',
                style: {
                    'background-color': '#A5D6A7',      /* Soft Light Green */
                    'label': 'data(label)',
                    'color': '#1A1A1A',                /* Dark Gray Text */
                    'text-outline-width': 0,
                    'width': 40,
                    'height': 40,
                    'font-size': '13px',
                    'font-weight': '600',
                    'text-valign': 'center',
                    'text-halign': 'right',
                    'text-margin-x': 5
                }
            },
            {
                selector: 'edge',
                style: {
                    'width': 2,
                    'line-color': '#BDBDBD',           /* Subtle Gray Edges */
                    'target-arrow-color': '#BDBDBD',
                    'target-arrow-shape': 'triangle',
                    'curve-style': 'bezier',
                    'label': 'data(type)',
                    'color': '#757575',
                    'font-size': '10px',
                    'text-rotation': 'autorotate',
                    'text-margin-y': -10
                }
            }
        ]
    });

    // Helper functions for UI
    const toggleSpinner = (id, show) => {
        const spinner = document.getElementById(id);
        if (show) spinner.classList.remove('d-none');
        else spinner.classList.add('d-none');
    };

    const showAlert = (message, isError = false) => {
        alert(isError ? "Error: " + message : message);
    };

    let uploadedFiles = null;

    document.getElementById('pdfFile').addEventListener('change', (e) => {
        uploadedFiles = e.target.files;
    });

    // 1. Process PDF (Knowledge Graph & Summary)
    document.getElementById('uploadForm').addEventListener('submit', async (e) => {
        e.preventDefault();
        if (!uploadedFiles || uploadedFiles.length === 0) return showAlert('Please select PDF files first', true);

        const btn = document.getElementById('btnUpload');
        btn.disabled = true;
        toggleSpinner('uploadSpinner', true);

        const formData = new FormData();
        for (let i = 0; i < uploadedFiles.length; i++) {
            formData.append('pdfs', uploadedFiles[i]);
        }

        try {
            const res = await fetch('/upload_pdf', { method: 'POST', body: formData });
            if (!res.ok) throw new Error(await res.text());
            const data = await res.json();

            // Render Graph
            document.querySelector('#cy .placeholder-text').style.display = 'none';
            cy.elements().remove();

            if (!data.entities || data.entities.length === 0) {
                showAlert("Knowledge Graph: No entities were extracted from these documents.", false);
            } else {
                const elements = [
                    ...data.entities.map(e => ({ data: { id: e.id, label: e.label } })),
                    ...data.relations.map((r, i) => ({ data: { id: 'edge' + i, source: r.source, target: r.target, type: r.type } }))
                ];
                cy.add(elements);
                // Use 'grid' or 'concentric' layout for instant $O(1)$ rendering without freezing
                cy.layout({ name: 'concentric', minNodeSpacing: 50 }).run();
                
                // Show download button
                document.getElementById('btnDownloadGraph').classList.remove('d-none');
            }

            // Display Mermaid Code
            if (data.mermaid) {
                const mermaidContainer = document.createElement('div');
                mermaidContainer.className = 'mt-4 p-3 bg-dark border border-secondary rounded';
                mermaidContainer.innerHTML = `
                    <h6 class="text-success mb-2">Mermaid Graph Code:</h6>
                    <pre class="text-light small mb-0" style="max-height: 200px; overflow-y: auto;"><code>${data.mermaid}</code></pre>
                    <button class="btn btn-sm btn-outline-info mt-2" onclick="navigator.clipboard.writeText(\`${data.mermaid.replace(/`/g, '\\`')}\`)">Copy Mermaid Code</button>
                `;
                document.getElementById('cy').appendChild(mermaidContainer);
            }

            // Render Alignment Summary
            let summaryHtml = `
                <h4 class="text-primary mb-3">Cross-Document Alignment</h4>
                <div class="mb-3">
                    <span class="badge ${data.homogeneity === 'Homogenous' ? 'bg-success' : 'bg-warning'} fs-6">${data.homogeneity}</span>
                </div>
                <div class="mb-4">
                    <h5 class="text-pink fw-bold mt-3" style="color: #F06292;">Overall Aggregated Summary</h5>
                    <p class="fs-6 lh-lg text-dark">${data.summary.replace(/\n/g, '<br>')}</p>
                </div>
            `;
            if (data.similarities && data.similarities.length > 0) {
                summaryHtml += `<h5 class="fw-bold mt-4" style="color: #67818A;">Key Similarities</h5><ul class="text-dark">` +
                    data.similarities.map(s => `<li>${s}</li>`).join('') + `</ul>`;
            }
            if (data.differences && data.differences.length > 0) {
                summaryHtml += `<h5 class="fw-bold mt-4" style="color: #67818A;">Main Differences</h5><ul class="text-dark">` +
                    data.differences.map(d => `<li>${d}</li>`).join('') + `</ul>`;
            }
            document.getElementById('summaryContent').innerHTML = summaryHtml;

            showAlert("Processing complete!");

        } catch (err) {
            showAlert(err.message, true);
        } finally {
            btn.disabled = false;
            toggleSpinner('uploadSpinner', false);
        }
    });

    // 2. Initialize RAG
    document.getElementById('btnInitRAG').addEventListener('click', async () => {
        if (!uploadedFiles || uploadedFiles.length === 0) return showAlert('Please select PDF files first', true);
        const btn = document.getElementById('btnInitRAG');
        btn.disabled = true;
        toggleSpinner('initRagSpinner', true);

        const formData = new FormData();
        for (let i = 0; i < uploadedFiles.length; i++) {
            formData.append('pdfs', uploadedFiles[i]);
        }

        try {
            const res = await fetch('/initialize_rag', { method: 'POST', body: formData });
            if (!res.ok) throw new Error(await res.text());
            const data = await res.json();
            showAlert(`RAG Initialized. Stored ${data.chunks_stored} chunks in Namespace: ${data.namespace}`);
            // Store namespace for generic querying later
            window.currentNamespace = data.namespace;
        } catch (err) {
            showAlert(err.message, true);
        } finally {
            btn.disabled = false;
            toggleSpinner('initRagSpinner', false);
        }
    });

    // 3. Generate FAQs
    document.getElementById('btnGenerateFAQs').addEventListener('click', async () => {
        if (!uploadedFiles || uploadedFiles.length === 0) return showAlert('Please select PDF files first', true);
        const btn = document.getElementById('btnGenerateFAQs');
        btn.disabled = true;
        toggleSpinner('faqSpinner', true);

        const formData = new FormData();
        for (let i = 0; i < uploadedFiles.length; i++) {
            formData.append('pdfs', uploadedFiles[i]);
        }

        try {
            const res = await fetch('/generate_faqs?num_faqs=5', { method: 'POST', body: formData });
            if (!res.ok) throw new Error(await res.text());
            const data = await res.json();

            let html = '<h4 class="text-info mb-4">Generated FAQs</h4>';
            data.faqs.forEach(f => {
                html += `
                    <div class="qa-card">
                        <h5 class="text-white mb-2">Q: ${f.question}</h5>
                        <p class="text-muted mb-0">A: ${f.answer}</p>
                    </div>
                `;
            });
            document.getElementById('qaContent').innerHTML = html;
            
            // Switch to QA tab automatically
            const qaTab = new bootstrap.Tab(document.getElementById('pills-qa-tab'));
            qaTab.show();

        } catch (err) {
            showAlert(err.message, true);
        } finally {
            btn.disabled = false;
            toggleSpinner('faqSpinner', false);
        }
    });

    // 4. Query RAG
    document.getElementById('btnAsk').addEventListener('click', async () => {
        const query = document.getElementById('queryInput').value.trim();
        if (!query) return;

        const namespace = window.currentNamespace || "default"; // Warning if not initialized
        if (!window.currentNamespace) alert("Warning: RAG not initialized for the current session. Querying 'default' namespace.");

        const btn = document.getElementById('btnAsk');
        btn.disabled = true;
        toggleSpinner('askSpinner', true);

        try {
            const res = await fetch(`/query_rag?query=${encodeURIComponent(query)}&namespace=${encodeURIComponent(namespace)}`, { method: 'POST' });
            if (!res.ok) throw new Error(await res.text());
            const data = await res.json();

            const existingHtml = document.getElementById('qaContent').innerHTML;
            const newQa = `
                <div class="qa-card mt-4 shadow-sm" style="border-left: 5px solid #F06292;">
                    <div class="d-flex justify-content-between align-items-center mb-2">
                        <h5 class="mb-0">Q: ${data.question}</h5>
                        ${data.metrics ? `
                            <div class="d-flex gap-2">
                                <span class="badge bg-secondary opacity-75" title="Faithfulness">🛡️ ${Math.round(data.metrics.faithfulness * 100)}%</span>
                                <span class="badge bg-secondary opacity-75" title="Relevance">🎯 ${Math.round(data.metrics.relevance * 100)}%</span>
                            </div>
                        ` : ''}
                    </div>
                    <p class="text-dark mb-2 fs-6">${data.answer.replace(/\n/g, '<br>')}</p>
                    <div class="d-flex justify-content-between align-items-center mt-3 pt-2 border-top border-light">
                        <small class="text-muted">Research: ${data.agentic_steps?.expanded_queries?.length || 0} Queries | ${data.agentic_steps?.reranked_count || 0} Key Facts</small>
                        <small class="text-pink cursor-pointer fw-bold" style="color: #F06292;" onclick="alert('Reasoning: ${data.metrics?.reasoning?.replace(/'/g, "\\'") || "No notes"}')">View Audit Log</small>
                    </div>
                </div>
            `;
            
            // If the QA content holds placeholder, remove it
            if(existingHtml.includes("Generated FAQs and Q&A")) {
                document.getElementById('qaContent').innerHTML = newQa;
            } else {
                document.getElementById('qaContent').innerHTML = newQa + existingHtml;
            }
            
            // Switch to QA tab automatically
            const qaTab = new bootstrap.Tab(document.getElementById('pills-qa-tab'));
            qaTab.show();
            document.getElementById('queryInput').value = '';

        } catch (err) {
            showAlert(err.message, true);
        } finally {
            btn.disabled = false;
            toggleSpinner('askSpinner', false);
        }
    });

    // 5. Download Graph as PNG
    document.getElementById('btnDownloadGraph').addEventListener('click', () => {
        if (!cy || cy.elements().length === 0) return;
        try {
            // Generate PNG string from Cytoscape canvas
            const b64 = cy.png({ bg: '#FDF6EC', full: true, scale: 2 });
            const link = document.createElement('a');
            link.href = b64;
            link.download = 'Knowledge_Graph.png';
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
        } catch (e) {
            showAlert("Failed to capture image: " + e.message, true);
        }
    });
});
