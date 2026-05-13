// 渲染项目卡片
function renderProjects() {
    const grid = document.getElementById('projectGrid');
    grid.innerHTML = projects.map(project => `
        <div class="project-card" onclick="openModal(${project.id})">
            <div class="project-number">${project.id}</div>
            <h3>${project.title}</h3>
            <p>${project.description}</p>
            <div class="metrics">
                ${project.metrics.map(m => `<span class="metric">${m}</span>`).join('')}
            </div>
        </div>
    `).join('');
}

// 打开模态框
function openModal(projectId) {
    const project = projects.find(p => p.id === projectId);
    document.getElementById('modalTitle').textContent = `Project ${project.id}: ${project.title}`;
    document.getElementById('modalSubtitle').textContent = project.subtitle;
    document.getElementById('overview').innerHTML = project.overview;
    document.getElementById('results').innerHTML = project.results;
    document.getElementById('code').innerHTML = `<div class="code-block">${project.code}</div>`;
    document.getElementById('future').innerHTML = project.future;
    document.getElementById('projectModal').style.display = 'block';
    document.body.style.overflow = 'hidden';
}

// 关闭模态框
function closeModal() {
    document.getElementById('projectModal').style.display = 'none';
    document.body.style.overflow = 'auto';
}

// 切换Tab
function switchTab(tabName) {
    document.querySelectorAll('.tab').forEach(tab => tab.classList.remove('active'));
    event.target.classList.add('active');
    
    document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));
    document.getElementById(tabName).classList.add('active');
}

// 点击模态框外部关闭
window.onclick = function(event) {
    const modal = document.getElementById('projectModal');
    if (event.target === modal) {
        closeModal();
    }
}

// 初始化
renderProjects();
