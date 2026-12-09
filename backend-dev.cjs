const { upAll, downAll } = require('docker-compose')
const { join } = require('path')
const { execFileSync } = require('child_process')
const { createHash } = require('crypto')
const { existsSync, readFileSync, readdirSync, statSync, writeFileSync } = require('fs')

const containerFolder = join(__dirname, 'backend')
const statusFile = join(__dirname, '.docker-build-status.json')
const serviceName = 'our_autoseg'
const sessionId = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
const dependencyPaths = [
    '.dockerignore',
    'Cargo.lock',
    'Cargo.toml',
    'Dockerfile',
    'about.hbs',
    'about.toml',
    'build.rs',
    'compose.dev.yml',
    'compose.gpu.dev.yml',
    'compose.gpu.yml',
    'compose.yml',
    'licenses',
    'src',
    'tests'
]

function fileHash(path) {
    const hash = createHash('sha256')
    hash.update(readFileSync(path))
    return hash.digest('hex')
}

function computeDependencyHash() {
    const hash = createHash('sha256')
    for (const dependencyPath of dependencyPaths) {
        updatePathHash(hash, dependencyPath)
    }
    return hash.digest('hex')
}

function updatePathHash(hash, relativePath) {
    const absolutePath = join(containerFolder, relativePath)
    if (!existsSync(absolutePath)) {
        hash.update(`${relativePath}:missing;`)
        return
    }

    const stats = statSync(absolutePath)
    if (stats.isDirectory()) {
        hash.update(`${relativePath}:dir;`)
        for (const child of readdirSync(absolutePath).sort()) {
            updatePathHash(hash, `${relativePath}/${child}`)
        }
        return
    }

    if (stats.isFile()) {
        hash.update(`${relativePath}:file:`)
        hash.update(fileHash(absolutePath))
        hash.update(';')
    }
}

function readPreviousStatus() {
    if (!existsSync(statusFile)) {
        return {}
    }
    try {
        return JSON.parse(readFileSync(statusFile, 'utf8'))
    } catch (_e) {
        return {}
    }
}

const dependencyHash = computeDependencyHash()
const previousStatus = readPreviousStatus()
// Older sessions recorded the current hash before Compose ran. Only a
// successful start established that those inputs produced a usable image.
const lastStartedHash = previousStatus.last_started_dependency_hash
    ?? (previousStatus.ready_at ? previousStatus.dependency_hash : null)
const shouldBuild = lastStartedHash !== dependencyHash

const state = {
    session_id: sessionId,
    service: serviceName,
    compose_file: null,
    last_started_dependency_hash: lastStartedHash,
    rebuild_required: shouldBuild,
    phase: 'initializing',
    started_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
    error: null
}

function writeStatus(patch = {}) {
    Object.assign(state, patch)
    state.updated_at = new Date().toISOString()
    try {
        writeFileSync(statusFile, JSON.stringify(state, null, 2))
    } catch (e) {
        console.error('Failed to write docker status file:', e)
    }
}

function checkGpu() {
    try {
        execFileSync('nvidia-smi', { stdio: 'ignore' })
        return true
    } catch (e) {
        return false
    }
}

const hasGpu = checkGpu()
const composeFile = hasGpu ? 'compose.gpu.dev.yml' : 'compose.dev.yml'
state.compose_file = composeFile

console.log(`Hardware Check: ${hasGpu ? 'NVIDIA GPU Detected ?' : 'No GPU Detected ?'}`)
const composeOptions = { cwd: containerFolder, config: composeFile, log: false }
let retryTimer
let retryDelay = 5000

function composeError(error) {
    return error.err?.trim() || error.message || String(error)
}

function startWhenDockerIsReady() {
    try {
        execFileSync('docker', ['info', '--format', '{{.ServerVersion}}'], { stdio: 'ignore', timeout: 5000 })
    } catch {
        if (state.phase !== 'waiting-for-docker') {
            console.log('Waiting for Docker to start...')
            writeStatus({ phase: 'waiting-for-docker' })
        }
        retryTimer = setTimeout(startWhenDockerIsReady, retryDelay)
        retryDelay = Math.min(retryDelay * 2, 30000)
        return
    }

    console.log(`Starting Docker container using ${composeFile}...`)
    console.log(shouldBuild ? 'Building the backend image...' : 'Reusing the existing image...')
    writeStatus({
        phase: shouldBuild ? 'building' : 'starting',
        last_started_dependency_hash: shouldBuild ? null : lastStartedHash
    })
    upAll({ ...composeOptions, commandOptions: shouldBuild ? ['--build'] : [] })
        .then(() => {
            writeStatus({
                phase: 'running',
                last_started_dependency_hash: dependencyHash,
                ready_at: new Date().toISOString()
            })
        })
        .catch((error) => {
            writeStatus({ phase: 'error', error: composeError(error) })
            console.error('Failed to start plugin docker environment.', error)
        })
}

async function cleanup() {
    clearTimeout(retryTimer)
    if (state.phase === 'stopping') return
    try {
        if (state.phase !== 'waiting-for-docker') {
            console.log('Shutting down Docker container')
            writeStatus({ phase: 'stopping' })
            await downAll(composeOptions)
        }
        writeStatus({ phase: 'stopped', stopped_at: new Date().toISOString() })
    } catch (error) {
        writeStatus({ phase: 'error', error: composeError(error) })
        console.error(error)
    }
    process.exit()
}

process.on('SIGINT', cleanup)
process.on('SIGTERM', cleanup)
startWhenDockerIsReady()
setInterval(() => {}, 1000)
