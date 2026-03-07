/**
 * MapLibre-based map view for waterway-v0 visualization.
 *
 * Features:
 * - Heading-Up mode: Ship fixed at center, map rotates with heading
 * - North-Up mode: Traditional north-up view
 * - ENC vector tiles from Tegola (depare, lndare, coalne, depcnt, lights, etc.)
 * - Dynamic layers for ego, targets, boundary, route, trajectory
 * - Smooth interpolation between updates
 * - WGS84 coordinate support
 */

// ENC layer color palette (ECDIS-inspired dark theme)
const ENC_COLORS = {
  background: '#0B1020',
  water_deep: '#0C223A',
  water_shallow: '#1A3550',
  water_very_shallow: '#2B4560',
  land: '#1B2438',
  land_stroke: '#2A3856',
  coastline: '#5F7E9D',
  depth_contour: '#2B4B66',
  fairway: '#1E3A5F',
  anchorage: '#2A4A3A',
  restricted: '#4A2A3A',
  caution: '#4A3A2A',
  tss_zone: '#3A3A4A',
  tss_boundary: '#5A5A6A',
  lights: '#FFE066',
  buoy_lateral_port: '#FF4444',
  buoy_lateral_starboard: '#44FF44',
  buoy_cardinal: '#FFFF44',
  buoy_special: '#FFAA00',
  hazard: '#FF5555',
  wreck: '#AA3333',
  sounding: '#6688AA'
};

class WaterwayMapView {
  constructor(containerId, options = {}) {
    this.containerId = containerId;
    this.map = null;
    this.viewMode = 'heading-up'; // 'heading-up' or 'north-up'
    this.currentPayload = null;
    this.initialized = false;

    // ENC layers enabled state
    this.encLayersEnabled = true;
    const urlParams = new URLSearchParams(window.location.search);
    const urlTegola = urlParams.get('tegola');
    const defaultTegola = `${window.location.protocol}//${window.location.hostname}:8080`;
    this.tegolaUrl = options.tegolaUrl || urlTegola || defaultTegola;
    this._encDisabledReason = null;
    this._encErrorLoggedAtMs = 0;
    this._cachedEncLoading = false;
    this._cachedEncAreaId = null;
    this._boundaryZoomSet = false;
    this._channelBearing = null;  // computed from fairway features
    this._channelFrame = null;    // principal axis frame for channel centerline lock
    this.channelCenterLock = true;

    // Navigation mode state
    this.followMode = true;  // When true, camera follows ego
    this.pitch = 56;         // Slightly steeper cockpit perspective
    this.egoOffset = [0, 0.22]; // Put ego lower to expose more forward traffic context

    // Interpolation state for smooth camera movement
    this.lastUpdateTime = 0;
    this.interpolationTarget = null;
    this.animationFrame = null;
    this.lastEgoState = null;  // For interpolation
    this.currentEgoState = null;  // Current interpolated state
    this.interpolationStartTime = 0;
    this.interpolationDuration = 100;  // ms, matches expected update interval

    // Performance tracking
    this.frameCount = 0;
    this.lastFpsTime = performance.now();
    this.currentFps = 0;

    // Debug HUD state
    this.debugHudEnabled = false;

    // Targets cache for incremental updates
    this._targetsCache = {};

    // Default center (will be updated on first payload)
    this.defaultCenter = [121.5, 31.2]; // Shanghai area
    this.defaultZoom = 14;

    this._initMap();
  }

  _initMap() {
    // Create map with a dark style suitable for navigation
    this.map = new maplibregl.Map({
      container: this.containerId,
      style: {
        version: 8,
        name: 'Waterway Navigation',
        // Required for text layers (soundings, labels)
        glyphs: 'https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf',
        sources: {},
        layers: [
          {
            id: 'background',
            type: 'background',
            paint: {
              'background-color': ENC_COLORS.background
            }
          }
        ]
      },
      center: this.defaultCenter,
      zoom: this.defaultZoom,
      bearing: 0,
      pitch: this.pitch,  // Start with navigation perspective
      attributionControl: false
    });

    this.map.on('load', async () => {
      await this._initENCLayers();
      this._initDynamicLayers();
      this._initDebugHud();
      this._startInterpolationLoop();
      this.initialized = true;
      console.log('[MapView] Map initialized with ENC layers');
    });

    // Disable rotation via drag in heading-up mode (map bearing is controlled programmatically)
    this.map.dragRotate.disable();
    this.map.touchZoomRotate.disableRotation();

    // Handle user interaction to disable follow mode
    this.map.on('dragstart', () => {
      if (this.followMode) {
        this._setFollowMode(false);
      }
    });

    this.map.on('wheel', () => {
      // Allow wheel zoom without disabling follow mode
    });
  }

  async _initENCLayers() {
    const map = this.map;

    // Check if Tegola is available before adding ENC layers
    let capabilities = null;
    try {
      const response = await fetch(`${this.tegolaUrl}/capabilities/enc.json`, { mode: 'cors' });
      if (!response.ok) throw new Error(`capabilities http ${response.status}`);
      capabilities = await response.json();
    } catch (e) {
      console.warn('[MapView] Tegola connection failed, skipping ENC layers:', e.message || e);
      return;
    }

    // If capabilities provides a center, use it as a better default view.
    if (capabilities && Array.isArray(capabilities.center) && capabilities.center.length >= 2) {
      const [lon, lat, z] = capabilities.center;
      if (Number.isFinite(lon) && Number.isFinite(lat)) {
        this.defaultCenter = [lon, lat];
        if (Number.isFinite(z)) this.defaultZoom = z;
        map.jumpTo({ center: this.defaultCenter, zoom: this.defaultZoom });
      }
    }

    // Add Tegola MVT source for ENC data
    map.addSource('enc', {
      type: 'vector',
      tiles: [`${this.tegolaUrl}/maps/enc/{z}/{x}/{y}.pbf`],
      minzoom: 0,
      maxzoom: 18
    });

    // Handle source errors gracefully
    map.on('error', (e) => {
      if (e.sourceId === 'enc') {
        const now = Date.now();
        // Avoid spamming the console: at most once per 2 seconds.
        if (now - this._encErrorLoggedAtMs > 2000) {
          this._encErrorLoggedAtMs = now;
          console.warn('[MapView] ENC tile error:', e.error?.message || e);
        }

        // If the tile source is failing hard (e.g., DB missing tables), disable ENC
        // to prevent continuous retries and keep the app usable with dynamic overlays.
        const msg = String(e.error?.message || '');
        if (!this._encDisabledReason && (msg.includes('SQLSTATE') || msg.includes('Internal Server Error') || msg.includes('Failed to fetch'))) {
          this._disableENC(
            'ENC tiles unavailable. Tegola reachable but tile requests fail (likely PostGIS missing S-57 tables). ' +
            'Verify you imported ENC into the same DB used by Tegola, then reload.'
          );
        }
      }
    });

    // Preflight a single tile request to fail-fast (avoid a blank map + endless errors).
    try {
      const testUrl = `${this.tegolaUrl}/maps/enc/0/0/0.pbf`;
      const res = await fetch(testUrl, { mode: 'cors' });
      if (!res.ok) {
        throw new Error(`tile http ${res.status}`);
      }
    } catch (e) {
      this._disableENC(
        `ENC tiles preflight failed (${e.message || e}). ` +
        'Tegola is up, but the ENC tables may be missing or empty.'
      );
      return;
    }

    // === Display Base Layers ===

    // Depth areas (DEPARE) - color by depth
    map.addLayer({
      id: 'enc-depare',
      type: 'fill',
      source: 'enc',
      'source-layer': 'depare',
      minzoom: 0,
      maxzoom: 18,
      paint: {
        'fill-color': [
          'case',
          ['<', ['get', 'drval1'], 5], ENC_COLORS.water_very_shallow,
          ['<', ['get', 'drval1'], 10], ENC_COLORS.water_shallow,
          ENC_COLORS.water_deep
        ],
        'fill-opacity': 0.8
      }
    });

    // Land areas (LNDARE)
    map.addLayer({
      id: 'enc-lndare',
      type: 'fill',
      source: 'enc',
      'source-layer': 'lndare',
      minzoom: 0,
      maxzoom: 18,
      paint: {
        'fill-color': ENC_COLORS.land,
        'fill-opacity': 1
      }
    });

    map.addLayer({
      id: 'enc-lndare-outline',
      type: 'line',
      source: 'enc',
      'source-layer': 'lndare',
      minzoom: 0,
      maxzoom: 18,
      paint: {
        'line-color': ENC_COLORS.land_stroke,
        'line-width': 1
      }
    });

    // Coastline (COALNE)
    map.addLayer({
      id: 'enc-coalne',
      type: 'line',
      source: 'enc',
      'source-layer': 'coalne',
      minzoom: 4,
      maxzoom: 18,
      paint: {
        'line-color': ENC_COLORS.coastline,
        'line-width': ['interpolate', ['linear'], ['zoom'], 8, 1, 14, 2]
      }
    });

    // Depth contours (DEPCNT)
    map.addLayer({
      id: 'enc-depcnt',
      type: 'line',
      source: 'enc',
      'source-layer': 'depcnt',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'line-color': ENC_COLORS.depth_contour,
        'line-width': 0.5,
        'line-opacity': 0.7
      }
    });

    // === Areas and Zones ===

    // Fairways (FAIRWY)
    map.addLayer({
      id: 'enc-fairwy',
      type: 'fill',
      source: 'enc',
      'source-layer': 'fairwy',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'fill-color': ENC_COLORS.fairway,
        'fill-opacity': 0.4
      }
    });

    // Anchorage areas (ACHARE)
    map.addLayer({
      id: 'enc-achare',
      type: 'fill',
      source: 'enc',
      'source-layer': 'achare',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'fill-color': ENC_COLORS.anchorage,
        'fill-opacity': 0.3
      }
    });

    // Restricted areas (RESARE)
    map.addLayer({
      id: 'enc-resare',
      type: 'fill',
      source: 'enc',
      'source-layer': 'resare',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'fill-color': ENC_COLORS.restricted,
        'fill-opacity': 0.3
      }
    });

    // Caution areas (CTNARE)
    map.addLayer({
      id: 'enc-ctnare',
      type: 'fill',
      source: 'enc',
      'source-layer': 'ctnare',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'fill-color': ENC_COLORS.caution,
        'fill-opacity': 0.3
      }
    });

    // Traffic separation zone (TSEZNE)
    map.addLayer({
      id: 'enc-tsezne',
      type: 'fill',
      source: 'enc',
      'source-layer': 'tsezne',
      minzoom: 6,
      maxzoom: 18,
      paint: {
        'fill-color': ENC_COLORS.tss_zone,
        'fill-opacity': 0.4
      }
    });

    // Traffic separation boundary (TSSBND)
    map.addLayer({
      id: 'enc-tssbnd',
      type: 'line',
      source: 'enc',
      'source-layer': 'tssbnd',
      minzoom: 6,
      maxzoom: 18,
      paint: {
        'line-color': ENC_COLORS.tss_boundary,
        'line-width': 2,
        'line-dasharray': [4, 2]
      }
    });

    // === Additional Navigation Layers ===

    // Traffic separation lane parts (TSSLPT) - traffic lanes
    map.addLayer({
      id: 'enc-tsslpt',
      type: 'fill',
      source: 'enc',
      'source-layer': 'tsslpt',
      minzoom: 6,
      maxzoom: 18,
      paint: {
        'fill-color': ENC_COLORS.tss_zone,
        'fill-opacity': 0.3
      }
    });

    // Recommended track (RECTRC) - navigation routes
    map.addLayer({
      id: 'enc-rectrc',
      type: 'line',
      source: 'enc',
      'source-layer': 'rectrc',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'line-color': '#00AA00',
        'line-width': 2,
        'line-dasharray': [6, 3]
      }
    });

    // Navigation line (NAVLNE)
    map.addLayer({
      id: 'enc-navlne',
      type: 'line',
      source: 'enc',
      'source-layer': 'navlne',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'line-color': '#0066CC',
        'line-width': 1.5,
        'line-dasharray': [4, 4]
      }
    });

    // Precautionary area (PRCARE)
    map.addLayer({
      id: 'enc-prcare',
      type: 'fill',
      source: 'enc',
      'source-layer': 'prcare',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'fill-color': '#FFAA00',
        'fill-opacity': 0.2
      }
    });

    // Precautionary area outline
    map.addLayer({
      id: 'enc-prcare-outline',
      type: 'line',
      source: 'enc',
      'source-layer': 'prcare',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'line-color': '#FFAA00',
        'line-width': 2,
        'line-dasharray': [3, 3]
      }
    });

    // Inshore traffic zone (ISTZNE)
    map.addLayer({
      id: 'enc-istzne',
      type: 'fill',
      source: 'enc',
      'source-layer': 'istzne',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'fill-color': '#88AADD',
        'fill-opacity': 0.25
      }
    });

    // Dredged area (DRGARE) - maintained channels
    map.addLayer({
      id: 'enc-drgare',
      type: 'fill',
      source: 'enc',
      'source-layer': 'drgare',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'fill-color': '#AADDEE',
        'fill-opacity': 0.3
      }
    });

    // Dredged area outline
    map.addLayer({
      id: 'enc-drgare-outline',
      type: 'line',
      source: 'enc',
      'source-layer': 'drgare',
      minzoom: 8,
      maxzoom: 18,
      paint: {
        'line-color': '#4488AA',
        'line-width': 1,
        'line-dasharray': [2, 2]
      }
    });

    // === Hazards ===

    // Obstructions (OBSTRN)
    map.addLayer({
      id: 'enc-obstrn',
      type: 'circle',
      source: 'enc',
      'source-layer': 'obstrn',
      minzoom: 10,
      maxzoom: 18,
      paint: {
        'circle-radius': 4,
        'circle-color': ENC_COLORS.hazard,
        'circle-stroke-color': '#FFFFFF',
        'circle-stroke-width': 1
      }
    });

    // Wrecks (WRECKS)
    map.addLayer({
      id: 'enc-wrecks',
      type: 'circle',
      source: 'enc',
      'source-layer': 'wrecks',
      minzoom: 10,
      maxzoom: 18,
      paint: {
        'circle-radius': 5,
        'circle-color': ENC_COLORS.wreck,
        'circle-stroke-color': '#FFFFFF',
        'circle-stroke-width': 1
      }
    });

    // Underwater rocks (UWTROC)
    map.addLayer({
      id: 'enc-uwtroc',
      type: 'circle',
      source: 'enc',
      'source-layer': 'uwtroc',
      minzoom: 10,
      maxzoom: 18,
      paint: {
        'circle-radius': 3,
        'circle-color': ENC_COLORS.hazard,
        'circle-stroke-color': '#FFFFFF',
        'circle-stroke-width': 1
      }
    });

    // === Navigation Aids ===

    // Lights (LIGHTS)
    map.addLayer({
      id: 'enc-lights',
      type: 'circle',
      source: 'enc',
      'source-layer': 'lights',
      minzoom: 11,
      maxzoom: 18,
      paint: {
        'circle-radius': 5,
        'circle-color': ENC_COLORS.lights,
        'circle-stroke-color': '#000000',
        'circle-stroke-width': 1
      }
    });

    // Lateral buoys (BOYLAT) - red/green by catlam
    map.addLayer({
      id: 'enc-boylat',
      type: 'circle',
      source: 'enc',
      'source-layer': 'boylat',
      minzoom: 11,
      maxzoom: 18,
      paint: {
        'circle-radius': 4,
        'circle-color': [
          'case',
          ['==', ['get', 'catlam'], 1], ENC_COLORS.buoy_lateral_port,
          ['==', ['get', 'catlam'], 2], ENC_COLORS.buoy_lateral_starboard,
          ENC_COLORS.buoy_special
        ],
        'circle-stroke-color': '#FFFFFF',
        'circle-stroke-width': 1
      }
    });

    // Cardinal buoys (BOYCAR)
    map.addLayer({
      id: 'enc-boycar',
      type: 'circle',
      source: 'enc',
      'source-layer': 'boycar',
      minzoom: 11,
      maxzoom: 18,
      paint: {
        'circle-radius': 4,
        'circle-color': ENC_COLORS.buoy_cardinal,
        'circle-stroke-color': '#000000',
        'circle-stroke-width': 1
      }
    });

    // Special purpose buoys (BOYSPP)
    map.addLayer({
      id: 'enc-boyspp',
      type: 'circle',
      source: 'enc',
      'source-layer': 'boyspp',
      minzoom: 11,
      maxzoom: 18,
      paint: {
        'circle-radius': 4,
        'circle-color': ENC_COLORS.buoy_special,
        'circle-stroke-color': '#FFFFFF',
        'circle-stroke-width': 1
      }
    });

    // === Soundings (high zoom only) ===

    map.addLayer({
      id: 'enc-soundg',
      type: 'symbol',
      source: 'enc',
      'source-layer': 'soundg',
      minzoom: 13,
      maxzoom: 18,
      layout: {
        'text-field': ['to-string', ['round', ['get', 'depth']]],
        'text-size': 10,
        'text-allow-overlap': false
      },
      paint: {
        'text-color': ENC_COLORS.sounding,
        'text-halo-color': '#000000',
        'text-halo-width': 1
      }
    });

    console.log('[MapView] ENC layers initialized');
  }

  _disableENC(reason) {
    this._encDisabledReason = reason || 'ENC disabled';
    this.encLayersEnabled = false;

    // Remove ENC layers + source if present to stop tile fetch retries.
    const encLayerIds = [
      'enc-depare', 'enc-lndare', 'enc-lndare-outline', 'enc-coalne', 'enc-depcnt',
      'enc-fairwy', 'enc-achare', 'enc-resare', 'enc-ctnare', 'enc-tsezne', 'enc-tssbnd',
      'enc-tsslpt', 'enc-rectrc', 'enc-navlne', 'enc-prcare', 'enc-prcare-outline',
      'enc-istzne', 'enc-drgare', 'enc-drgare-outline',
      'enc-obstrn', 'enc-wrecks', 'enc-uwtroc',
      'enc-lights', 'enc-boylat', 'enc-boycar', 'enc-boyspp',
      'enc-soundg',
      'enc-cache-depare', 'enc-cache-lndare', 'enc-cache-coalne', 'enc-cache-depcnt',
      'enc-cache-fairwy', 'enc-cache-achare', 'enc-cache-resare', 'enc-cache-ctnare',
      'enc-cache-hazards', 'enc-cache-lights', 'enc-cache-buoys'
    ];
    for (const id of encLayerIds) {
      if (this.map.getLayer(id)) this.map.removeLayer(id);
    }
    if (this.map.getSource('enc')) this.map.removeSource('enc');

    this._showMapBanner(this._encDisabledReason, 'warning');
    console.warn('[MapView] ENC disabled:', this._encDisabledReason);
  }

  _showMapBanner(message, level = 'info') {
    const container = document.getElementById(this.containerId);
    if (!container) return;

    let banner = container.querySelector('.map-status-banner');
    if (!banner) {
      banner = document.createElement('div');
      banner.className = 'map-status-banner';
      banner.style.position = 'absolute';
      banner.style.left = '10px';
      banner.style.bottom = '10px';
      banner.style.right = '10px';
      banner.style.zIndex = '1000';
      banner.style.padding = '10px 12px';
      banner.style.borderRadius = '6px';
      banner.style.fontSize = '12px';
      banner.style.fontFamily = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, \"Liberation Mono\", \"Courier New\", monospace';
      banner.style.background = 'rgba(0,0,0,0.45)';
      banner.style.backdropFilter = 'blur(6px)';
      banner.style.border = '1px solid rgba(255,255,255,0.12)';
      container.appendChild(banner);
    }

    banner.style.color = level === 'warning' ? '#FFB020' : '#E6EEF7';
    banner.textContent = message;
  }

  async _loadCachedENC(areaId) {
    this._cachedEncLoading = true;
    try {
      const res = await fetch(`/api/enc-cache/${areaId}`, { mode: 'cors' });
      if (!res.ok) throw new Error(`http ${res.status}`);
      const geojson = await res.json();
      this._initCachedENCLayers(geojson);
      this._cachedEncAreaId = areaId;
      this._autoFitChannelZoom(geojson);
      this._computeChannelBearing(geojson);
      if (this._channelBearing !== null) {
        this.viewMode = 'channel-up';
      }
      this._showMapBanner(`ENC cache loaded for ${areaId} (offline mode)`, 'info');
      console.log(`[MapView] Loaded ENC cache for ${areaId}`);
    } catch (e) {
      console.warn('[MapView] Failed to load ENC cache:', e?.message || e);
    } finally {
      this._cachedEncLoading = false;
    }
  }

  _initCachedENCLayers(geojson) {
    const map = this.map;
    if (!geojson || !Array.isArray(geojson.features)) return;

    if (map.getSource('enc-cache')) {
      map.getSource('enc-cache').setData(geojson);
      return;
    }

    map.addSource('enc-cache', {
      type: 'geojson',
      data: geojson
    });

    // Insert ENC cache layers BEFORE 'boundary-line' so dynamic overlays
    // (boundary, route, ego, targets) render on top of ENC chart data.
    const beforeLayer = this.map.getLayer('boundary-line') ? 'boundary-line' : undefined;

    map.addLayer({
      id: 'enc-cache-depare',
      type: 'fill',
      source: 'enc-cache',
      filter: ['==', ['get', 'layer'], 'depare'],
      paint: {
        'fill-color': [
          'case',
          ['<', ['coalesce', ['to-number', ['get', 'drval1']], 99], 5], ENC_COLORS.water_very_shallow,
          ['<', ['coalesce', ['to-number', ['get', 'drval1']], 99], 10], ENC_COLORS.water_shallow,
          ENC_COLORS.water_deep
        ],
        'fill-opacity': 0.78
      }
    }, beforeLayer);

    map.addLayer({
      id: 'enc-cache-lndare',
      type: 'fill',
      source: 'enc-cache',
      filter: ['==', ['get', 'layer'], 'lndare'],
      paint: {
        'fill-color': ENC_COLORS.land,
        'fill-opacity': 1
      }
    }, beforeLayer);

    map.addLayer({
      id: 'enc-cache-coalne',
      type: 'line',
      source: 'enc-cache',
      filter: ['==', ['get', 'layer'], 'coalne'],
      paint: {
        'line-color': ENC_COLORS.coastline,
        'line-width': ['interpolate', ['linear'], ['zoom'], 8, 1, 14, 2]
      }
    }, beforeLayer);

    map.addLayer({
      id: 'enc-cache-depcnt',
      type: 'line',
      source: 'enc-cache',
      filter: ['==', ['get', 'layer'], 'depcnt'],
      paint: {
        'line-color': ENC_COLORS.depth_contour,
        'line-width': 0.6,
        'line-opacity': 0.75
      }
    }, beforeLayer);

    map.addLayer({
      id: 'enc-cache-fairwy',
      type: 'fill',
      source: 'enc-cache',
      filter: ['==', ['get', 'layer'], 'fairwy'],
      paint: {
        'fill-color': ENC_COLORS.fairway,
        'fill-opacity': 0.35
      }
    }, beforeLayer);

    map.addLayer({
      id: 'enc-cache-achare',
      type: 'fill',
      source: 'enc-cache',
      filter: ['==', ['get', 'layer'], 'achare'],
      paint: {
        'fill-color': ENC_COLORS.anchorage,
        'fill-opacity': 0.25
      }
    }, beforeLayer);

    map.addLayer({
      id: 'enc-cache-resare',
      type: 'fill',
      source: 'enc-cache',
      filter: ['==', ['get', 'layer'], 'resare'],
      paint: {
        'fill-color': ENC_COLORS.restricted,
        'fill-opacity': 0.24
      }
    }, beforeLayer);

    map.addLayer({
      id: 'enc-cache-ctnare',
      type: 'fill',
      source: 'enc-cache',
      filter: ['==', ['get', 'layer'], 'ctnare'],
      paint: {
        'fill-color': ENC_COLORS.caution,
        'fill-opacity': 0.24
      }
    }, beforeLayer);

    map.addLayer({
      id: 'enc-cache-hazards',
      type: 'circle',
      source: 'enc-cache',
      filter: ['in', ['get', 'layer'], ['literal', ['obstrn', 'wrecks']]],
      paint: {
        'circle-radius': 3.8,
        'circle-color': '#ff6666',
        'circle-stroke-color': '#ffffff',
        'circle-stroke-width': 0.8
      }
    }, beforeLayer);

    map.addLayer({
      id: 'enc-cache-lights',
      type: 'circle',
      source: 'enc-cache',
      filter: ['==', ['get', 'layer'], 'lights'],
      paint: {
        'circle-radius': 3.4,
        'circle-color': ENC_COLORS.lights,
        'circle-stroke-color': '#000',
        'circle-stroke-width': 0.7
      }
    }, beforeLayer);

    map.addLayer({
      id: 'enc-cache-buoys',
      type: 'circle',
      source: 'enc-cache',
      filter: ['in', ['get', 'layer'], ['literal', ['boylat', 'boycar', 'boyspp']]],
      paint: {
        'circle-radius': 3.2,
        'circle-color': [
          'case',
          ['==', ['get', 'layer'], 'boylat'], '#ff6f6f',
          ['==', ['get', 'layer'], 'boycar'], '#ffe36c',
          '#f2ab5d'
        ],
        'circle-stroke-color': '#fff',
        'circle-stroke-width': 0.7
      }
    }, beforeLayer);
  }

  _initDynamicLayers() {
    const map = this.map;

    // Boundary source and layer
    map.addSource('boundary', {
      type: 'geojson',
      data: { type: 'FeatureCollection', features: [] }
    });

    map.addLayer({
      id: 'boundary-line',
      type: 'line',
      source: 'boundary',
      paint: {
        'line-color': '#78abdb',
        'line-width': 2,
        'line-opacity': 0.9
      }
    });

    // Route source and layer
    map.addSource('route', {
      type: 'geojson',
      data: { type: 'FeatureCollection', features: [] }
    });

    map.addLayer({
      id: 'route-line',
      type: 'line',
      source: 'route',
      paint: {
        'line-color': '#ffe68c',
        'line-width': 2,
        'line-dasharray': [4, 2],
        'line-opacity': 0.8
      }
    });

    // Trajectory source and layer
    map.addSource('trajectory', {
      type: 'geojson',
      data: { type: 'FeatureCollection', features: [] }
    });

    map.addLayer({
      id: 'trajectory-line',
      type: 'line',
      source: 'trajectory',
      paint: {
        'line-color': '#00ffc0',
        'line-width': 2,
        'line-opacity': 0.5
      }
    });

    // Ego forward channel centerline (HUD guidance)
    map.addSource('ego-guidance', {
      type: 'geojson',
      data: { type: 'FeatureCollection', features: [] }
    });

    map.addLayer({
      id: 'ego-guidance-line',
      type: 'line',
      source: 'ego-guidance',
      paint: {
        'line-color': '#8FE8FF',
        'line-width': 2.5,
        'line-opacity': 0.8,
        'line-dasharray': [2, 2]
      }
    });

    // Ego short-horizon predicted trajectory (uses current speed + action)
    map.addSource('ego-prediction', {
      type: 'geojson',
      data: { type: 'FeatureCollection', features: [] }
    });

    map.addLayer({
      id: 'ego-prediction-line',
      type: 'line',
      source: 'ego-prediction',
      paint: {
        'line-color': '#54f2b3',
        'line-width': 3,
        'line-opacity': 0.85
      }
    });

    // Goal source and layer
    map.addSource('goal', {
      type: 'geojson',
      data: { type: 'FeatureCollection', features: [] }
    });

    map.addLayer({
      id: 'goal-circle',
      type: 'circle',
      source: 'goal',
      paint: {
        'circle-radius': 20,
        'circle-color': 'transparent',
        'circle-stroke-color': '#ffe68c',
        'circle-stroke-width': 3,
        'circle-opacity': 0.8
      }
    });

    // Targets source and layer
    map.addSource('targets', {
      type: 'geojson',
      data: { type: 'FeatureCollection', features: [] }
    });

    map.addLayer({
      id: 'targets-glow',
      type: 'circle',
      source: 'targets',
      paint: {
        'circle-radius': [
          'interpolate', ['linear'], ['get', 'distance'],
          0, 28,
          500, 20,
          2000, 12
        ],
        'circle-color': [
          'interpolate', ['linear'], ['get', 'risk'],
          0, '#44AA44',
          0.35, '#FFAA00',
          0.75, '#FF5F5F'
        ],
        'circle-opacity': [
          'interpolate', ['linear'], ['get', 'risk'],
          0, 0.18,
          1, 0.5
        ],
        'circle-blur': 0.8
      }
    });

    // Target heading vectors (only for close targets)
    map.addSource('target-vectors', {
      type: 'geojson',
      data: { type: 'FeatureCollection', features: [] }
    });

    map.addLayer({
      id: 'target-vectors-line',
      type: 'line',
      source: 'target-vectors',
      paint: {
        'line-color': '#FFAA00',
        'line-width': 2,
        'line-opacity': 0.7
      }
    });

    // Ego ship source and layer (symbol with rotation)
    map.addSource('ego', {
      type: 'geojson',
      data: { type: 'FeatureCollection', features: [] }
    });

    // Create ship icons (ego + target mini-model)
    this._createShipImages();
  }

  _createShipImages() {
    this._createTargetShipImage();
    this._createEgoShipImage();
  }

  _createEgoShipImage() {
    const size = 48;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');

    // Draw triangle pointing up (north)
    ctx.fillStyle = '#00ff88';
    ctx.strokeStyle = '#00cc6a';
    ctx.lineWidth = 2;

    ctx.beginPath();
    ctx.moveTo(size / 2, 4);           // Nose (top center)
    ctx.lineTo(size - 8, size - 6);    // Stern right
    ctx.lineTo(size / 2, size - 12);   // Stern center notch
    ctx.lineTo(8, size - 6);           // Stern left
    ctx.closePath();

    ctx.fill();
    ctx.stroke();

    const imageData = ctx.getImageData(0, 0, size, size);

    if (!this.map.hasImage('ego-ship')) {
      this.map.addImage('ego-ship', {
        width: size,
        height: size,
        data: imageData.data
      });
    }

    // Add ego layer with symbol
    if (!this.map.getLayer('ego-symbol')) {
      this.map.addLayer({
        id: 'ego-symbol',
        type: 'symbol',
        source: 'ego',
        layout: {
          'icon-image': 'ego-ship',
          'icon-size': 0.75,
          'icon-allow-overlap': true,
          // Keep ego aligned to the viewport. In heading-up mode, the map rotates; ego stays pointing up.
          'icon-rotation-alignment': 'viewport',
          'icon-rotate': ['get', 'rotation']
        }
      });
    }
  }

  _createTargetShipImage() {
    const size = 44;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');

    // Simple vessel silhouette (white SDF source for runtime coloring)
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = '#FFFFFF';
    ctx.beginPath();
    ctx.moveTo(size / 2, 4);
    ctx.lineTo(size - 10, size * 0.62);
    ctx.lineTo(size / 2, size - 4);
    ctx.lineTo(10, size * 0.62);
    ctx.closePath();
    ctx.fill();

    // Bridge block
    ctx.fillRect(size * 0.44, size * 0.43, size * 0.12, size * 0.16);

    const imageData = ctx.getImageData(0, 0, size, size);
    if (!this.map.hasImage('target-ship')) {
      this.map.addImage('target-ship', {
        width: size,
        height: size,
        data: imageData.data
      }, { sdf: true });
    }

    if (!this.map.getLayer('targets-symbol')) {
      this.map.addLayer({
        id: 'targets-symbol',
        type: 'symbol',
        source: 'targets',
        layout: {
          'icon-image': 'target-ship',
          'icon-size': [
            '*',
            [
              'interpolate', ['linear'], ['get', 'distance'],
              0, 1.3,
              500, 1.0,
              2000, 0.65
            ],
            [
              'interpolate', ['linear'], ['get', 'risk'],
              0, 1.0,
              1, 1.35
            ]
          ],
          'icon-allow-overlap': true,
          'icon-ignore-placement': true,
          'icon-rotation-alignment': 'map',
          'icon-rotate': ['get', 'heading']
        },
        paint: {
          'icon-color': [
            'interpolate', ['linear'], ['get', 'risk'],
            0, '#62d67f',
            0.4, '#f1c65a',
            0.75, '#ff6e6e'
          ],
          'icon-opacity': 0.95
        }
      });
    }
  }

  setViewMode(mode) {
    this.viewMode = mode;
    if (this.currentPayload) {
      this._updateView(this.currentPayload, true);
    }
    console.log(`[MapView] View mode set to: ${mode}`);
  }

  setChannelCenterLock(enabled) {
    this.channelCenterLock = !!enabled;
    if (this.currentPayload && this.followMode) {
      this._updateView(this.currentPayload, true);
    }
  }

  // Follow mode: when enabled, camera follows ego; when disabled, user can pan freely
  setFollowMode(enabled) {
    this._setFollowMode(enabled);
    if (enabled && this.currentPayload) {
      this._updateView(this.currentPayload, true);
    }
  }

  _setFollowMode(enabled) {
    this.followMode = enabled;
    // Emit event for UI to update
    const event = new CustomEvent('followModeChanged', { detail: { enabled } });
    document.dispatchEvent(event);
    console.log(`[MapView] Follow mode: ${enabled ? 'ON' : 'OFF'}`);
  }

  // Pitch control: 0 = top-down, 56 = cockpit perspective
  setPitch(pitch) {
    this.pitch = Math.max(0, Math.min(60, pitch));
    this.map.easeTo({ pitch: this.pitch, duration: 300 });
    console.log(`[MapView] Pitch set to: ${this.pitch}°`);
  }

  togglePitch() {
    // Toggle between 0° (top-down) and 56° (cockpit perspective)
    this.setPitch(this.pitch > 20 ? 0 : 56);
  }

  // Get current state for UI
  getState() {
    return {
      viewMode: this.viewMode,
      followMode: this.followMode,
      pitch: this.pitch,
      encEnabled: this.encLayersEnabled
    };
  }

  toggleENCLayers(enabled) {
    this.encLayersEnabled = enabled;
    const encLayerIds = [
      'enc-depare', 'enc-lndare', 'enc-lndare-outline', 'enc-coalne', 'enc-depcnt',
      'enc-fairwy', 'enc-achare', 'enc-resare', 'enc-ctnare', 'enc-tsezne', 'enc-tssbnd',
      'enc-tsslpt', 'enc-rectrc', 'enc-navlne', 'enc-prcare', 'enc-prcare-outline',
      'enc-istzne', 'enc-drgare', 'enc-drgare-outline',
      'enc-obstrn', 'enc-wrecks', 'enc-uwtroc',
      'enc-lights', 'enc-boylat', 'enc-boycar', 'enc-boyspp',
      'enc-soundg'
    ];

    encLayerIds.forEach(layerId => {
      if (this.map.getLayer(layerId)) {
        this.map.setLayoutProperty(layerId, 'visibility', enabled ? 'visible' : 'none');
      }
    });

    console.log(`[MapView] ENC layers ${enabled ? 'enabled' : 'disabled'}`);
  }

  update(payload) {
    if (!this.initialized || !payload) return;

    this.currentPayload = payload;
    this._maybeLoadCachedENC(payload);

    // Update all layers
    this._updateBoundary(payload);
    this._updateRoute(payload);
    this._updateTrajectory(payload);
    this._updateGoal(payload);
    this._updateGuidance(payload);
    this._updateTargets(payload);
    this._updateEgo(payload);
    this._updateView(payload, false);
    this._updateCompass(payload);
  }

  _maybeLoadCachedENC(payload) {
    // If Tegola ENC source is available, keep using it.
    if (this.map.getSource('enc')) return;
    if (this._cachedEncLoading) return;

    let areaId = payload?.env_info?.area_id || null;
    if (!areaId) {
      const el = document.getElementById('areaId');
      if (el && el.value) areaId = el.value;
    }
    if (!areaId || areaId === this._cachedEncAreaId) return;
    // Store ego WGS84 for auto-zoom channel width calculation
    if (payload?.ego?.wgs84) {
      this._egoWgs84 = payload.ego.wgs84;
    }
    this._loadCachedENC(areaId);
  }

  _autoFitChannelZoom(geojson) {
    if (this._boundaryZoomSet) return;
    if (!geojson || !Array.isArray(geojson.features)) return;

    // Use coastline features to determine the river/channel width.
    // Coastlines trace both banks; their longitude spread gives the waterway width.
    const coastlines = geojson.features.filter(f => f.properties?.layer === 'coalne');
    if (coastlines.length === 0) return;

    // Collect all coastline coordinates
    const allCoords = [];
    const collectCoords = (coords) => {
      for (const c of coords) {
        if (Array.isArray(c[0])) {
          collectCoords(c);
        } else {
          allCoords.push(c);
        }
      }
    };
    for (const f of coastlines) {
      if (f.geometry?.coordinates) collectCoords(f.geometry.coordinates);
    }
    if (allCoords.length < 2) return;

    // If we have an ego position, use coastlines near the ego for a local width estimate
    let filteredCoords = allCoords;
    if (this._egoWgs84 && this._egoWgs84[1]) {
      const egoLat = this._egoWgs84[1];
      const latRange = 0.015; // ~1.7km band around ego latitude
      filteredCoords = allCoords.filter(c => Math.abs(c[1] - egoLat) < latRange);
      if (filteredCoords.length < 2) filteredCoords = allCoords;
    }

    let minLon = Infinity, maxLon = -Infinity;
    let minLat = Infinity, maxLat = -Infinity;
    for (const [lon, lat] of filteredCoords) {
      minLon = Math.min(minLon, lon);
      maxLon = Math.max(maxLon, lon);
      minLat = Math.min(minLat, lat);
      maxLat = Math.max(maxLat, lat);
    }

    if (!isFinite(minLon)) return;

    const midLat = (minLat + maxLat) / 2;
    const mPerDegLon = 111320 * Math.cos(midLat * Math.PI / 180);
    const widthM = (maxLon - minLon) * mPerDegLon;
    const heightM = (maxLat - minLat) * 111320;

    // Channel width: for river channels, use the cross-track dimension.
    // Use the shorter bbox dimension as the channel width.
    const channelWidth = Math.min(widthM, heightM);
    if (channelWidth < 100) return; // sanity check

    // Zoom so channelWidth fills 85% of viewport width
    const container = this.map.getContainer();
    const vpWidth = container.clientWidth;
    const desiredMpp = channelWidth / (vpWidth * 0.85);
    const zoom = Math.log2(156543.03392 * Math.cos(midLat * Math.PI / 180) / desiredMpp);

    this.defaultZoom = Math.max(10, Math.min(17, Math.round(zoom * 10) / 10));
    this.map.setZoom(this.defaultZoom);
    this._boundaryZoomSet = true;
    console.log(`[MapView] Auto-fit zoom to ${this.defaultZoom} (channel width ${channelWidth.toFixed(0)}m, from ${filteredCoords.length} coastline points)`);
  }

  _computeChannelBearing(geojson) {
    if (this._channelBearing !== null) return;
    const fairways = geojson.features.filter(f => f.properties?.layer === 'fairwy');
    if (!fairways.length) return;

    // Find largest fairway by vertex count
    const largest = fairways.reduce((a, b) => {
      const aLen = a.geometry?.coordinates?.[0]?.length || 0;
      const bLen = b.geometry?.coordinates?.[0]?.length || 0;
      return bLen > aLen ? b : a;
    });

    const coords = largest.geometry?.coordinates?.[0];
    if (!coords || coords.length < 3) return;

    // Find northernmost and southernmost points
    let northIdx = 0, southIdx = 0;
    for (let i = 1; i < coords.length; i++) {
      if (coords[i][1] > coords[northIdx][1]) northIdx = i;
      if (coords[i][1] < coords[southIdx][1]) southIdx = i;
    }

    // Downstream bearing (north -> south)
    const dLon = coords[southIdx][0] - coords[northIdx][0];
    const dLat = coords[southIdx][1] - coords[northIdx][1];
    // atan2(dLon, dLat) gives bearing from north
    this._channelBearing = (Math.atan2(dLon, dLat) * 180 / Math.PI + 360) % 360;
    console.log(`[MapView] Channel bearing: ${this._channelBearing.toFixed(1)}`);

    // Build a simple channel frame (principal axis) for centerline camera lock.
    const allCoords = [];
    const collect = (arr) => {
      if (!Array.isArray(arr)) return;
      for (const c of arr) {
        if (Array.isArray(c?.[0])) {
          collect(c);
        } else if (Array.isArray(c) && c.length >= 2 && Number.isFinite(c[0]) && Number.isFinite(c[1])) {
          allCoords.push(c);
        }
      }
    };
    fairways.forEach((f) => collect(f.geometry?.coordinates));
    if (allCoords.length < 5) return;

    let meanLon = 0;
    let meanLat = 0;
    for (const [lon, lat] of allCoords) {
      meanLon += lon;
      meanLat += lat;
    }
    meanLon /= allCoords.length;
    meanLat /= allCoords.length;

    const mPerDegLat = 111320;
    const mPerDegLon = 111320 * Math.cos(meanLat * Math.PI / 180);

    // Convert lon/lat to local metric plane for robust axis estimation.
    const pts = allCoords.map(([lon, lat]) => [
      (lon - meanLon) * mPerDegLon,
      (lat - meanLat) * mPerDegLat
    ]);

    let cx = 0;
    let cy = 0;
    for (const [x, y] of pts) {
      cx += x;
      cy += y;
    }
    cx /= pts.length;
    cy /= pts.length;

    let sxx = 0;
    let syy = 0;
    let sxy = 0;
    for (const [x, y] of pts) {
      const dx = x - cx;
      const dy = y - cy;
      sxx += dx * dx;
      syy += dy * dy;
      sxy += dx * dy;
    }
    const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    let ax = Math.cos(theta);
    let ay = Math.sin(theta);

    // Align axis sign with downstream channel bearing.
    const bearingRad = this._channelBearing * Math.PI / 180;
    const bx = Math.sin(bearingRad);
    const by = Math.cos(bearingRad);
    if ((ax * bx + ay * by) < 0) {
      ax = -ax;
      ay = -ay;
    }

    this._channelFrame = {
      originLon: meanLon,
      originLat: meanLat,
      mPerDegLon,
      mPerDegLat,
      centerX: cx,
      centerY: cy,
      axisX: ax,
      axisY: ay
    };
  }

  _updateBoundary(payload) {
    if (!payload.boundary) return;

    let coordinates = [];

    // Prefer WGS84 coordinates if available
    if (payload.boundary.wgs84_vertices && payload.boundary.wgs84_vertices.length > 0) {
      coordinates = payload.boundary.wgs84_vertices;
    } else if (payload.boundary.vertices && payload.projection) {
      // Convert local to WGS84 using projection info
      coordinates = payload.boundary.vertices.map(v =>
        this._localToWgs84(v, payload.projection)
      );
    } else {
      return; // No usable coordinates
    }

    // Close the polygon
    if (coordinates.length > 2) {
      coordinates = [...coordinates, coordinates[0]];
    }

    this.map.getSource('boundary').setData({
      type: 'Feature',
      geometry: {
        type: 'LineString',
        coordinates: coordinates
      }
    });
  }

  _updateRoute(payload) {
    if (!payload.route) return;

    let coordinates = [];

    if (payload.route.wgs84_waypoints && payload.route.wgs84_waypoints.length > 0) {
      coordinates = payload.route.wgs84_waypoints;
    } else if (payload.route.waypoints && payload.projection) {
      coordinates = payload.route.waypoints.map(w =>
        this._localToWgs84(w, payload.projection)
      );
    }

    if (coordinates.length < 2) return;

    this.map.getSource('route').setData({
      type: 'Feature',
      geometry: {
        type: 'LineString',
        coordinates: coordinates
      }
    });
  }

  _updateTrajectory(payload) {
    if (!payload.trajectory || payload.trajectory.length < 2) return;

    let coordinates;

    const ego = payload?.ego;
    const egoWgs84 = this._resolveWgs84Coordinate(ego?.wgs84, ego?.position, payload.projection);

    if (payload.projection) {
      coordinates = payload.trajectory.map(p =>
        this._localToWgs84NearAnchor(p, payload.projection, ego?.position, egoWgs84)
      );
    } else if (payload.ego.wgs84) {
      // Fallback: just use ego position as single point
      coordinates = [payload.ego.wgs84];
    } else {
      return;
    }

    this.map.getSource('trajectory').setData({
      type: 'Feature',
      geometry: {
        type: 'LineString',
        coordinates: coordinates
      }
    });
  }

  _updateGoal(payload) {
    if (!payload.goal || !payload.goal.position) return;

    let coordinates;
    const ego = payload?.ego;
    const egoWgs84 = this._resolveWgs84Coordinate(ego?.wgs84, ego?.position, payload.projection);

    if (payload.projection) {
      coordinates = this._localToWgs84NearAnchor(
        payload.goal.position,
        payload.projection,
        ego?.position,
        egoWgs84,
      );
    } else {
      // Use estimated position based on ego if no projection
      return;
    }

    this.map.getSource('goal').setData({
      type: 'Feature',
      geometry: {
        type: 'Point',
        coordinates: coordinates
      }
    });
  }

  _updateGuidance(payload) {
    const guidanceSource = this.map.getSource('ego-guidance');
    const predictionSource = this.map.getSource('ego-prediction');
    if (!guidanceSource || !predictionSource) return;

    const ego = payload?.ego;
    if (!ego || !payload.projection || !Array.isArray(ego.position)) {
      const empty = { type: 'FeatureCollection', features: [] };
      guidanceSource.setData(empty);
      predictionSource.setData(empty);
      return;
    }

    const egoWgs84 = this._resolveWgs84Coordinate(ego.wgs84, ego.position, payload.projection);
    if (!egoWgs84) {
      const empty = { type: 'FeatureCollection', features: [] };
      guidanceSource.setData(empty);
      predictionSource.setData(empty);
      return;
    }

    const x0 = ego.position[0];
    const y0 = ego.position[1];
    let headingDeg = ego.heading_deg_nautical ?? 0;
    let speed = ego.speed ?? 0;

    // Forward centerline from current heading.
    const forwardLengthM = Math.max(700, Math.min(2200, speed * 180));
    const guideSteps = 16;
    const guidanceLocal = [];
    for (let i = 0; i <= guideSteps; i++) {
      const d = (forwardLengthM * i) / guideSteps;
      const h = headingDeg * Math.PI / 180;
      const px = x0 + Math.sin(h) * d;
      const py = y0 + Math.cos(h) * d;
      guidanceLocal.push([px, py]);
    }
    const guidanceCoords = guidanceLocal.map((point) =>
      this._localToWgs84NearAnchor(point, payload.projection, ego.position, egoWgs84)
    );

    guidanceSource.setData({
      type: 'FeatureCollection',
      features: [{
        type: 'Feature',
        geometry: { type: 'LineString', coordinates: guidanceCoords },
        properties: {}
      }]
    });

    // Predicted trajectory (short horizon) using current action command.
    const action = payload.action || {};
    const headingRateRad = Number.isFinite(action.heading_rate) ? action.heading_rate : 0;
    const acceleration = Number.isFinite(action.acceleration) ? action.acceleration : 0;

    const dt = 3;         // seconds
    const horizonSec = 45;
    const predictionLocal = [];
    let px = x0;
    let py = y0;
    let pv = speed;
    let ph = headingDeg;

    predictionLocal.push([px, py]);
    for (let t = dt; t <= horizonSec; t += dt) {
      pv = Math.max(0, Math.min(22, pv + acceleration * dt));
      ph += (headingRateRad * 180 / Math.PI) * dt;

      const h = ph * Math.PI / 180;
      px += Math.sin(h) * pv * dt;
      py += Math.cos(h) * pv * dt;
      predictionLocal.push([px, py]);
    }
    const predictionCoords = predictionLocal.map((point) =>
      this._localToWgs84NearAnchor(point, payload.projection, ego.position, egoWgs84)
    );

    predictionSource.setData({
      type: 'FeatureCollection',
      features: [{
        type: 'Feature',
        geometry: { type: 'LineString', coordinates: predictionCoords },
        properties: {}
      }]
    });
  }

  _updateTargets(payload) {
    if (!payload.targets || payload.targets.length === 0) {
      this.map.getSource('targets').setData({
        type: 'FeatureCollection',
        features: []
      });
      this.map.getSource('target-vectors').setData({
        type: 'FeatureCollection',
        features: []
      });
      this._targetsCache = {};
      return;
    }

    // Always rebuild from full payload to avoid visual lag of rings/vectors.
    // Target count is typically small (top-k), so correctness is preferred.
    this._targetsCache = {};
    payload.targets.forEach(target => {
      const feature = this._createTargetFeature(target, payload);
      if (feature) {
        this._targetsCache[target.id] = feature;
      }
    });

    // Build features from cache
    const features = Object.values(this._targetsCache).filter(f => f && f.point).map(f => f.point);
    const vectorFeatures = Object.values(this._targetsCache).filter(f => f && f.vector).map(f => f.vector);

    this.map.getSource('targets').setData({
      type: 'FeatureCollection',
      features: features
    });

    this.map.getSource('target-vectors').setData({
      type: 'FeatureCollection',
      features: vectorFeatures
    });
  }

  _createTargetFeature(target, payload) {
    const coordinates = this._resolveWgs84Coordinate(
      target.wgs84,
      target.position,
      payload.projection,
    );
    if (!coordinates) {
      return null;
    }

    const heading = target.heading_deg_nautical ?? target.heading_deg ?? 0;
    const distance = target.distance ?? 1000;
    const risk = Math.max(0, Math.min(1, 1 - distance / 2000));

    const pointFeature = {
      type: 'Feature',
      geometry: { type: 'Point', coordinates },
      properties: { id: target.id, heading, distance, risk }
    };

    let vectorFeature = null;
    const VECTOR_DISTANCE_THRESHOLD = 1200;
    const VECTOR_LENGTH_SCALE = 30;

    if (distance < VECTOR_DISTANCE_THRESHOLD && target.velocity) {
      const speed = Math.sqrt(target.velocity[0] ** 2 + target.velocity[1] ** 2);

      if (speed > 0.5) {
        const vectorLength = speed * VECTOR_LENGTH_SCALE;
        const headingRad = heading * Math.PI / 180;
        const dx = vectorLength * Math.sin(headingRad);
        const dy = vectorLength * Math.cos(headingRad);

        let endCoordinates;
        if (this._hasUsableWgs84Coordinate(target.wgs84)) {
          endCoordinates = this._offsetWgs84ByMeters(target.wgs84, dx, dy);
        } else if (payload.projection) {
          const endLocal = [target.position[0] + dx, target.position[1] + dy];
          endCoordinates = this._localToWgs84NearAnchor(
            endLocal,
            payload.projection,
            target.position,
            coordinates,
          );
        } else {
          const metersPerDegreeLat = 111320;
          const metersPerDegreeLon = 111320 * Math.cos(coordinates[1] * Math.PI / 180);
          endCoordinates = [
            coordinates[0] + dx / metersPerDegreeLon,
            coordinates[1] + dy / metersPerDegreeLat
          ];
        }

        vectorFeature = {
          type: 'Feature',
          geometry: { type: 'LineString', coordinates: [coordinates, endCoordinates] },
          properties: { id: target.id, speed }
        };
      }
    }

    return { point: pointFeature, vector: vectorFeature };
  }

  _updateEgo(payload) {
    if (!payload.ego) return;

    const coordinates = this._resolveWgs84Coordinate(
      payload.ego.wgs84,
      payload.ego.position,
      payload.projection,
    );
    if (!coordinates) {
      return;
    }

    // Get heading (nautical: 0=North, clockwise)
    const heading = payload.ego.heading_deg_nautical ?? 0;

    // In heading-up mode, ego always points up (rotation = 0)
    // In channel-up mode, ego rotates relative to channel axis
    // In north-up mode, ego rotates with heading
    let rotation;
    if (this.viewMode === 'channel-up' && this._channelBearing !== null) {
      rotation = heading - this._channelBearing;
    } else if (this.viewMode === 'heading-up') {
      rotation = 0;
    } else {
      rotation = heading;
    }

    this.map.getSource('ego').setData({
      type: 'Feature',
      geometry: {
        type: 'Point',
        coordinates: coordinates
      },
      properties: {
        rotation: rotation
      }
    });
  }

  _updateView(payload, force = false) {
    if (!payload.ego) return;

    // Skip camera updates if follow mode is disabled
    if (!this.followMode && !force) return;

    let center = this._resolveWgs84Coordinate(
      payload.ego.wgs84,
      payload.ego.position,
      payload.projection,
    );
    if (!center) {
      return;
    }

    const heading = payload.ego.heading_deg_nautical ?? 0;

    // In channel-up mode, optionally lock camera center to channel centerline.
    // This keeps the channel axis near screen center for stable demo capture.
    if (
      this.channelCenterLock &&
      this.viewMode === 'channel-up' &&
      this._channelFrame &&
      Array.isArray(center) &&
      center.length >= 2
    ) {
      const f = this._channelFrame;
      const egoX = (center[0] - f.originLon) * f.mPerDegLon;
      const egoY = (center[1] - f.originLat) * f.mPerDegLat;
      const relX = egoX - f.centerX;
      const relY = egoY - f.centerY;
      const cross = relX * (-f.axisY) + relY * f.axisX;

      // Prevent huge jumps if fairway axis estimation is off.
      const limitedCross = Math.max(-600, Math.min(600, cross));
      const targetX = egoX - limitedCross * (-f.axisY);
      const targetY = egoY - limitedCross * f.axisX;

      center = [
        f.originLon + targetX / f.mPerDegLon,
        f.originLat + targetY / f.mPerDegLat
      ];
    }

    // In heading-up mode, rotate the map opposite to heading so ship always points up
    // In channel-up mode, rotate so channel axis points up
    // In north-up mode, bearing is 0 (north up)
    let bearing;
    if (this.viewMode === 'channel-up' && this._channelBearing !== null) {
      bearing = -this._channelBearing;
    } else if (this.viewMode === 'heading-up') {
      bearing = -heading;
    } else {
      bearing = 0;
    }

    // Calculate offset in pixels to place ego below center (navigation app style)
    const container = this.map.getContainer();
    const offsetY = container.clientHeight * this.egoOffset[1];
    const offsetX = container.clientWidth * this.egoOffset[0];

    if (force) {
      // Force immediate update (e.g., on mode change)
      this.map.jumpTo({
        center: center,
        bearing: bearing,
        pitch: this.pitch,
        offset: [offsetX, offsetY]
      });
      // Reset interpolation state
      this.lastEgoState = { center, bearing };
      this.currentEgoState = { center, bearing };
      this.interpolationTarget = null;
    } else {
      // Use interpolation for smooth updates
      this._setInterpolationTarget(center, bearing);
    }
  }

  _updateCompass(payload) {
    const compassArrow = document.getElementById('compassArrow');
    if (!compassArrow) return;

    const heading = payload.ego?.heading_deg_nautical || 0;

    // In heading-up mode, compass shows North direction relative to screen
    // In channel-up mode, compass shows North relative to channel orientation
    // North is at -heading degrees from screen-up
    let rotation;
    if (this.viewMode === 'channel-up' && this._channelBearing !== null) {
      rotation = this._channelBearing;
    } else if (this.viewMode === 'heading-up') {
      rotation = heading;
    } else {
      rotation = 0;
    }

    compassArrow.style.transform = `rotate(${rotation}deg)`;
  }

  _localToWgs84(localPos, projection) {
    // Simple approximation for small areas
    // localPos is [x, y] in meters (local plane coordinates)
    // projection contains origin_lon, origin_lat

    if (
      !projection ||
      !Number.isFinite(projection.origin_lon) ||
      !Number.isFinite(projection.origin_lat)
    ) {
      return this.defaultCenter;
    }

    const x = localPos[0]; // meters east
    const y = localPos[1]; // meters north

    // Approximate conversion (good for small areas)
    const lat0 = projection.origin_lat;
    const lon0 = projection.origin_lon;

    // Degrees per meter
    const metersPerDegreeLat = 111320;
    const metersPerDegreeLon = 111320 * Math.cos(lat0 * Math.PI / 180);

    const lat = lat0 + y / metersPerDegreeLat;
    const lon = lon0 + x / metersPerDegreeLon;

    return [lon, lat];
  }

  _hasUsableWgs84Coordinate(coord) {
    return Array.isArray(coord) &&
      coord.length >= 2 &&
      Number.isFinite(coord[0]) &&
      Number.isFinite(coord[1]) &&
      (coord[0] !== 0 || coord[1] !== 0);
  }

  _offsetWgs84ByMeters(baseWgs84, dxMeters, dyMeters) {
    const lon = baseWgs84[0];
    const lat = baseWgs84[1];

    const metersPerDegreeLat = 111320;
    const cosLat = Math.max(0.01, Math.abs(Math.cos(lat * Math.PI / 180)));
    const metersPerDegreeLon = 111320 * cosLat;

    return [
      lon + dxMeters / metersPerDegreeLon,
      lat + dyMeters / metersPerDegreeLat,
    ];
  }

  _localToWgs84NearAnchor(localPos, projection, anchorLocalPos, anchorWgs84) {
    if (
      this._hasUsableWgs84Coordinate(anchorWgs84) &&
      Array.isArray(anchorLocalPos) &&
      anchorLocalPos.length >= 2 &&
      Array.isArray(localPos) &&
      localPos.length >= 2
    ) {
      const dx = localPos[0] - anchorLocalPos[0];
      const dy = localPos[1] - anchorLocalPos[1];
      return this._offsetWgs84ByMeters(anchorWgs84, dx, dy);
    }
    return this._localToWgs84(localPos, projection);
  }

  _resolveWgs84Coordinate(preferredWgs84, localPos, projection) {
    if (this._hasUsableWgs84Coordinate(preferredWgs84)) {
      return preferredWgs84;
    }
    if (Array.isArray(localPos) && localPos.length >= 2 && projection) {
      return this._localToWgs84(localPos, projection);
    }
    return null;
  }

  // =========================================================================
  // Interpolation System (smooth camera movement between WebSocket updates)
  // =========================================================================

  _startInterpolationLoop() {
    const loop = () => {
      this._interpolateFrame();
      this._updateFps();
      this.animationFrame = requestAnimationFrame(loop);
    };
    this.animationFrame = requestAnimationFrame(loop);
  }

  _interpolateFrame() {
    if (!this.followMode || !this.interpolationTarget || !this.lastEgoState) {
      return;
    }

    const now = performance.now();
    const elapsed = now - this.interpolationStartTime;
    const t = Math.min(1, elapsed / this.interpolationDuration);

    // Ease function (smooth step)
    const easedT = t * t * (3 - 2 * t);

    // Interpolate center
    const startCenter = this.lastEgoState.center;
    const endCenter = this.interpolationTarget.center;
    const currentCenter = [
      startCenter[0] + (endCenter[0] - startCenter[0]) * easedT,
      startCenter[1] + (endCenter[1] - startCenter[1]) * easedT
    ];

    // Interpolate bearing (use shortest angle path)
    const startBearing = this.lastEgoState.bearing;
    const endBearing = this.interpolationTarget.bearing;
    let bearingDiff = endBearing - startBearing;

    // Normalize to [-180, 180] to take shortest path
    while (bearingDiff > 180) bearingDiff -= 360;
    while (bearingDiff < -180) bearingDiff += 360;

    const currentBearing = startBearing + bearingDiff * easedT;

    // Update current state
    this.currentEgoState = {
      center: currentCenter,
      bearing: currentBearing
    };

    // Apply interpolated view (only if not at target yet)
    if (t < 1) {
      const container = this.map.getContainer();
      const offsetY = container.clientHeight * this.egoOffset[1];
      const offsetX = container.clientWidth * this.egoOffset[0];

      this.map.jumpTo({
        center: currentCenter,
        bearing: currentBearing,
        pitch: this.pitch,
        offset: [offsetX, offsetY]
      });
    }

    // Update debug HUD
    this._updateDebugHud();
  }

  _setInterpolationTarget(center, bearing) {
    // Save current state as start point
    if (this.currentEgoState) {
      this.lastEgoState = { ...this.currentEgoState };
    } else {
      this.lastEgoState = { center, bearing };
    }

    // Set new target
    this.interpolationTarget = { center, bearing };
    this.interpolationStartTime = performance.now();
  }

  _updateFps() {
    this.frameCount++;
    const now = performance.now();
    const elapsed = now - this.lastFpsTime;

    if (elapsed >= 1000) {
      this.currentFps = Math.round(this.frameCount * 1000 / elapsed);
      this.frameCount = 0;
      this.lastFpsTime = now;
    }
  }

  // =========================================================================
  // Debug HUD (heads-up display for development/verification)
  // =========================================================================

  _initDebugHud() {
    const container = document.getElementById(this.containerId);
    if (!container) return;

    const hud = document.createElement('div');
    hud.id = 'debug-hud';
    hud.style.cssText = `
      position: absolute;
      top: 10px;
      left: 10px;
      z-index: 1000;
      padding: 8px 12px;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 12px;
      background: rgba(0, 0, 0, 0.45);
      backdrop-filter: blur(6px);
      border: 1px solid rgba(255, 255, 255, 0.12);
      color: #E6EEF7;
      display: none;
      line-height: 1.6;
      min-width: 180px;
    `;
    hud.innerHTML = `
      <div style="color: #9AB0C8; margin-bottom: 4px; font-weight: 500;">Debug HUD</div>
      <div>FPS: <span id="hud-fps">--</span></div>
      <div>Bearing: <span id="hud-bearing">--</span>°</div>
      <div>Heading: <span id="hud-heading">--</span>°</div>
      <div>Speed: <span id="hud-speed">--</span> m/s</div>
      <div>Targets: <span id="hud-targets">--</span></div>
      <div>View: <span id="hud-view-mode">--</span></div>
      <div style="margin-top: 4px; color: #9AB0C8; font-size: 11px;">
        Δ bearing-heading: <span id="hud-delta">--</span>°
      </div>
    `;
    container.appendChild(hud);

    this.debugHud = hud;
  }

  _updateDebugHud() {
    if (!this.debugHudEnabled || !this.debugHud) return;

    const payload = this.currentPayload;
    const ego = payload?.ego || {};

    const heading = ego.heading_deg_nautical || 0;
    let bearing;
    if (this.viewMode === 'channel-up' && this._channelBearing !== null) {
      bearing = -this._channelBearing;
    } else if (this.viewMode === 'heading-up') {
      bearing = -heading;
    } else {
      bearing = 0;
    }
    const speed = ego.speed || 0;
    const targetsCount = payload?.targets?.length || 0;

    document.getElementById('hud-fps').textContent = this.currentFps;
    document.getElementById('hud-bearing').textContent = bearing.toFixed(1);
    document.getElementById('hud-heading').textContent = heading.toFixed(1);
    document.getElementById('hud-speed').textContent = speed.toFixed(2);
    document.getElementById('hud-targets').textContent = targetsCount;
    document.getElementById('hud-view-mode').textContent = this.viewMode;

    // Delta should be 0 in heading-up mode (bearing = -heading)
    const delta = bearing + heading;
    const deltaEl = document.getElementById('hud-delta');
    deltaEl.textContent = delta.toFixed(1);
    deltaEl.style.color = Math.abs(delta) < 0.1 ? '#44AA44' : '#FF5F5F';
  }

  toggleDebugHud() {
    this.debugHudEnabled = !this.debugHudEnabled;
    if (this.debugHud) {
      this.debugHud.style.display = this.debugHudEnabled ? 'block' : 'none';
    }
    console.log(`[MapView] Debug HUD: ${this.debugHudEnabled ? 'ON' : 'OFF'}`);
  }

  setDebugHud(enabled) {
    this.debugHudEnabled = enabled;
    if (this.debugHud) {
      this.debugHud.style.display = enabled ? 'block' : 'none';
    }
  }
}

window.WaterwayMapView = WaterwayMapView;


/**
 * ReplayController - Handles playback of recorded sessions
 *
 * Features:
 * - Load NDJSON recording files
 * - Play/pause/seek controls
 * - Variable playback speed (0.5x, 1x, 2x, 4x)
 * - Progress timeline
 * - Frame-by-frame navigation
 */
class ReplayController {
  constructor(mapView, options = {}) {
    this.mapView = mapView;
    this.frames = [];
    this.header = null;
    this.footer = null;
    this.currentFrameIndex = 0;
    this.isPlaying = false;
    this.playbackSpeed = 1.0;
    this.playbackTimer = null;

    // Callbacks
    this.onFrameChange = options.onFrameChange || (() => {});
    this.onPlayStateChange = options.onPlayStateChange || (() => {});
    this.onLoadComplete = options.onLoadComplete || (() => {});
    this.onError = options.onError || (() => {});
  }

  /**
   * Load a recording from URL
   */
  async loadFromUrl(url) {
    try {
      const response = await fetch(url);
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`);
      }
      const text = await response.text();
      return this.loadFromText(text);
    } catch (e) {
      this.onError(`Failed to load recording: ${e.message}`);
      throw e;
    }
  }

  /**
   * Load a recording from file
   */
  async loadFromFile(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = (e) => {
        try {
          this.loadFromText(e.target.result);
          resolve();
        } catch (err) {
          reject(err);
        }
      };
      reader.onerror = () => reject(new Error('Failed to read file'));
      reader.readAsText(file);
    });
  }

  /**
   * Parse NDJSON text and load frames
   */
  loadFromText(text) {
    this.frames = [];
    this.header = null;
    this.footer = null;
    this.currentFrameIndex = 0;

    const lines = text.trim().split('\n');

    for (const line of lines) {
      try {
        const record = JSON.parse(line);

        if (record.type === 'header') {
          this.header = record;
        } else if (record.type === 'footer') {
          this.footer = record;
        } else if (record.timestamp && record.payload) {
          this.frames.push(record);
        }
      } catch (e) {
        console.warn('[Replay] Failed to parse line:', e);
      }
    }

    if (this.frames.length === 0) {
      throw new Error('No valid frames found in recording');
    }

    // Sort frames by timestamp (should already be sorted, but ensure)
    this.frames.sort((a, b) => a.timestamp - b.timestamp);

    console.log(`[Replay] Loaded ${this.frames.length} frames`);

    this.onLoadComplete({
      frameCount: this.frames.length,
      duration: this.getDuration(),
      header: this.header,
      footer: this.footer
    });

    // Show first frame
    this.seek(0);
  }

  /**
   * Get total duration in seconds
   */
  getDuration() {
    if (this.frames.length < 2) return 0;
    return this.frames[this.frames.length - 1].timestamp - this.frames[0].timestamp;
  }

  /**
   * Get current playback time in seconds
   */
  getCurrentTime() {
    if (this.frames.length === 0) return 0;
    return this.frames[this.currentFrameIndex].timestamp - this.frames[0].timestamp;
  }

  /**
   * Get progress as fraction [0, 1]
   */
  getProgress() {
    if (this.frames.length <= 1) return 0;
    return this.currentFrameIndex / (this.frames.length - 1);
  }

  /**
   * Start playback
   */
  play() {
    if (this.isPlaying || this.frames.length === 0) return;

    this.isPlaying = true;
    this.onPlayStateChange(true);
    this._scheduleNextFrame();
    console.log('[Replay] Playing');
  }

  /**
   * Pause playback
   */
  pause() {
    if (!this.isPlaying) return;

    this.isPlaying = false;
    if (this.playbackTimer) {
      clearTimeout(this.playbackTimer);
      this.playbackTimer = null;
    }
    this.onPlayStateChange(false);
    console.log('[Replay] Paused');
  }

  /**
   * Toggle play/pause
   */
  togglePlay() {
    if (this.isPlaying) {
      this.pause();
    } else {
      this.play();
    }
  }

  /**
   * Seek to specific frame index
   */
  seek(frameIndex) {
    if (this.frames.length === 0) return;

    this.currentFrameIndex = Math.max(0, Math.min(frameIndex, this.frames.length - 1));
    this._displayCurrentFrame();

    // If playing, reschedule next frame
    if (this.isPlaying) {
      if (this.playbackTimer) {
        clearTimeout(this.playbackTimer);
      }
      this._scheduleNextFrame();
    }
  }

  /**
   * Seek to progress (0-1)
   */
  seekProgress(progress) {
    const frameIndex = Math.round(progress * (this.frames.length - 1));
    this.seek(frameIndex);
  }

  /**
   * Seek to time in seconds
   */
  seekTime(timeSeconds) {
    if (this.frames.length === 0) return;

    const startTime = this.frames[0].timestamp;
    const targetTime = startTime + timeSeconds;

    // Binary search for closest frame
    let low = 0;
    let high = this.frames.length - 1;

    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (this.frames[mid].timestamp < targetTime) {
        low = mid + 1;
      } else {
        high = mid;
      }
    }

    this.seek(low);
  }

  /**
   * Step forward one frame
   */
  stepForward() {
    this.pause();
    this.seek(this.currentFrameIndex + 1);
  }

  /**
   * Step backward one frame
   */
  stepBackward() {
    this.pause();
    this.seek(this.currentFrameIndex - 1);
  }

  /**
   * Set playback speed
   */
  setSpeed(speed) {
    this.playbackSpeed = Math.max(0.1, Math.min(10, speed));
    console.log(`[Replay] Speed set to ${this.playbackSpeed}x`);

    // Reschedule if playing
    if (this.isPlaying && this.playbackTimer) {
      clearTimeout(this.playbackTimer);
      this._scheduleNextFrame();
    }
  }

  /**
   * Clear loaded recording
   */
  clear() {
    this.pause();
    this.frames = [];
    this.header = null;
    this.footer = null;
    this.currentFrameIndex = 0;
  }

  // Private methods

  _displayCurrentFrame() {
    const frame = this.frames[this.currentFrameIndex];
    if (!frame || !frame.payload) return;

    // Update map view with frame payload
    if (this.mapView) {
      this.mapView.update(frame.payload);
    }

    // Notify listeners
    this.onFrameChange({
      frameIndex: this.currentFrameIndex,
      totalFrames: this.frames.length,
      time: this.getCurrentTime(),
      duration: this.getDuration(),
      progress: this.getProgress(),
      payload: frame.payload
    });
  }

  _scheduleNextFrame() {
    if (!this.isPlaying || this.currentFrameIndex >= this.frames.length - 1) {
      if (this.currentFrameIndex >= this.frames.length - 1) {
        // Reached end, pause
        this.pause();
      }
      return;
    }

    // Calculate delay until next frame
    const currentTime = this.frames[this.currentFrameIndex].timestamp;
    const nextTime = this.frames[this.currentFrameIndex + 1].timestamp;
    const delay = ((nextTime - currentTime) * 1000) / this.playbackSpeed;

    this.playbackTimer = setTimeout(() => {
      this.currentFrameIndex++;
      this._displayCurrentFrame();
      this._scheduleNextFrame();
    }, Math.max(1, delay));
  }
}

window.ReplayController = ReplayController;
